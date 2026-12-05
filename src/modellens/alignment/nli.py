"""Approach 3 — pretrained DeBERTa-v3 NLI (premise = evidence, hypothesis = claim).

Label order differs between checkpoints, so the mapping is read from ``config.id2label`` and
validated (``map_nli_label`` raises on unknown labels). Class probabilities express textual
entailment under the model, not verified factual correctness.
"""

from __future__ import annotations

import numpy as np

from modellens.alignment.base import AlignmentMethod, map_nli_label
from modellens.alignment.calibration import LinearMap, assert_no_test, fit_linear
from modellens.schemas import AlignmentPrediction, ClaimEvidencePair
from modellens.utils.device import free_memory, resolve_device
from modellens.utils.logging import get_logger

log = get_logger(__name__)


class NLIUnavailable(RuntimeError):
    pass


class NLIAligner(AlignmentMethod):
    name = "nli"

    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 16, max_length: int = 512,
                 label_map: dict[int, str] | None = None, score_map: LinearMap | None = None):
        self.model_name = model_name
        self.version = model_name
        self.device = resolve_device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        # default graded mapping: 5 + 5 * (p_support - p_contradiction), on the 0-10 scale
        self.score_map = score_map or LinearMap(a=5.0, b=5.0)
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:
            raise NLIUnavailable("transformers/torch not installed") from e
        try:
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        except Exception as e:
            raise NLIUnavailable(f"cannot load NLI checkpoint {model_name}: {e}") from e
        id2label = label_map or {int(k): v for k, v in self.model.config.id2label.items()}
        self.idx_to_class = {i: map_nli_label(lbl) for i, lbl in id2label.items()}
        if sorted(self.idx_to_class.values()) != ["contradiction", "insufficient", "support"]:
            raise NLIUnavailable(f"checkpoint {model_name} is not 3-way NLI: {id2label}")
        log.info("NLI %s on %s, label map %s", model_name, self.device, self.idx_to_class)

    def probabilities(self, pairs: list[ClaimEvidencePair]) -> np.ndarray:
        import torch

        out = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            enc = self.tok([p.evidence_text for p in batch], [p.claim_text for p in batch], truncation="only_first",
                           max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.float()
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        if self.device != "cpu":
            free_memory()
        if not out:
            return np.zeros((0, 3))
        probs = np.concatenate(out)
        # reorder columns to (support, contradiction, insufficient)
        order = [next(i for i, c in self.idx_to_class.items() if c == cls)
                 for cls in ("support", "contradiction", "insufficient")]
        return probs[:, order]

    def calibrate(self, dev_pairs: list[ClaimEvidencePair]) -> dict:
        assert_no_test(dev_pairs)
        graded = [p for p in dev_pairs if p.alignment_score is not None]
        probs = self.probabilities(graded)
        x = list(probs[:, 0] - probs[:, 1]) if len(graded) else []
        self.score_map = fit_linear(x, [p.alignment_score for p in graded], self.score_map)
        return {"score_map": self.score_map.to_dict(), "n_dev_graded": len(graded)}

    def predict(self, pairs: list[ClaimEvidencePair]) -> list[AlignmentPrediction]:
        probs = self.probabilities(pairs)
        labels = ("support", "contradiction", "insufficient")
        out = []
        for p, pr in zip(pairs, probs):
            lab = labels[int(np.argmax(pr))]
            out.append(self._pred(
                p, label=lab, probabilities={k: float(v) for k, v in zip(labels, pr)},
                alignment_score=None if lab == "insufficient" else self.score_map(float(pr[0] - pr[1])),
                confidence=float(pr.max()), rationale=f"NLI argmax ({self.model_name})"))
        return out
