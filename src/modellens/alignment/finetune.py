"""Approach 4 — OPTIONAL fine-tuned DeBERTa (disabled by default: alignment.finetune.enabled).

Joint classification (3-way) + masked regression (0-10 graded score) head on a DeBERTa encoder.
Training data must be either human-labelled TRAIN-split pairs or clearly identified weak labels;
``train`` refuses any pair from dev/test/model_heldout claims.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from modellens.alignment.base import AlignmentMethod
from modellens.schemas import AlignmentPrediction, ClaimEvidencePair
from modellens.utils.device import resolve_device
from modellens.utils.logging import get_logger

log = get_logger(__name__)
LABELS = ["support", "contradiction", "insufficient"]


def _build_model(base: str):
    import torch
    from torch import nn
    from transformers import AutoModel

    class JointHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base)
            h = self.encoder.config.hidden_size
            self.dropout = nn.Dropout(0.1)
            self.cls = nn.Linear(h, 3)
            self.reg = nn.Linear(h, 1)

        def forward(self, **enc):
            pooled = self.encoder(**enc).last_hidden_state[:, 0]
            pooled = self.dropout(pooled)
            return self.cls(pooled), torch.sigmoid(self.reg(pooled)).squeeze(-1) * 10.0

    return JointHead()


def train(train_pairs: list[ClaimEvidencePair], val_pairs: list[ClaimEvidencePair], cfg: dict, out_dir: Path,
          seed: int = 13) -> dict:
    ft = cfg["alignment"]["finetune"]
    if not ft.get("enabled"):
        raise RuntimeError("fine-tuning is disabled (alignment.finetune.enabled=false)")
    if any(p.split in ("dev", "test", "model_heldout") for p in train_pairs):
        raise ValueError("training pairs must come from the train split or weak labels only")
    if any(p.split in ("test", "model_heldout") for p in val_pairs):
        raise ValueError("validation must not use test pairs")
    train_pairs = [p for p in train_pairs if p.alignment_label]
    if len(train_pairs) < 50:
        raise ValueError(f"only {len(train_pairs)} labelled training pairs; refusing to fine-tune (<50)")
    import torch
    from torch import nn
    from transformers import AutoTokenizer

    torch.manual_seed(seed)
    random.seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    tok = AutoTokenizer.from_pretrained(ft["base_model"])
    model = _build_model(ft["base_model"]).to(device)
    counts = np.bincount([LABELS.index(p.alignment_label) for p in train_pairs], minlength=3).astype(float)
    weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float, device=device)
    ce = nn.CrossEntropyLoss(weight=weights)  # class-imbalance handling
    opt = torch.optim.AdamW(model.parameters(), lr=ft["lr"])

    def batches(pairs, shuffle):
        idx = list(range(len(pairs)))
        if shuffle:
            random.shuffle(idx)
        for i in range(0, len(idx), ft["batch_size"]):
            b = [pairs[j] for j in idx[i : i + ft["batch_size"]]]
            enc = tok([p.evidence_text for p in b], [p.claim_text for p in b], truncation="only_first",
                      max_length=cfg["alignment"]["nli"]["max_length"], padding=True, return_tensors="pt").to(device)
            y = torch.tensor([LABELS.index(p.alignment_label) for p in b], device=device)
            s = torch.tensor([p.alignment_score if p.alignment_score is not None else 0.0 for p in b], device=device)
            m = torch.tensor([p.alignment_score is not None for p in b], device=device, dtype=torch.float)
            yield enc, y, s, m

    def evaluate(pairs):
        from sklearn.metrics import f1_score

        model.eval()
        preds, gold = [], []
        with torch.no_grad():
            for enc, y, _, _ in batches(pairs, False):
                logits, _ = model(**enc)
                preds += logits.argmax(-1).cpu().tolist()
                gold += y.cpu().tolist()
        model.train()
        return f1_score(gold, preds, average="macro") if gold else 0.0

    best, bad, history = -1.0, 0, []
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(ft["epochs"]):
        model.train()
        for enc, y, s, m in batches(train_pairs, True):
            logits, reg = model(**enc)
            loss = ce(logits, y)
            if m.sum() > 0:  # regression loss masked for samples without a graded score
                loss = loss + ft["regression_loss_weight"] * (((reg - s) ** 2) * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        f1 = evaluate([p for p in val_pairs if p.alignment_label])
        history.append({"epoch": epoch + 1, "val_macro_f1": f1})
        log.info("epoch %d val macro-F1 %.3f", epoch + 1, f1)
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), out_dir / "model.pt")
            tok.save_pretrained(out_dir)
        else:
            bad += 1
            if bad >= ft["patience"]:
                break
    meta = {"base_model": ft["base_model"], "best_val_macro_f1": best, "history": history, "seed": seed,
            "n_train": len(train_pairs), "label_order": LABELS}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


class FinetunedAligner(AlignmentMethod):
    name = "finetuned"

    def __init__(self, ckpt_dir: Path, device: str = "auto", max_length: int = 512, batch_size: int = 16):
        import torch
        from transformers import AutoTokenizer

        meta = json.loads((ckpt_dir / "meta.json").read_text())
        self.version = f"finetuned:{meta['base_model']}"
        self.device = resolve_device(device)
        self.tok = AutoTokenizer.from_pretrained(ckpt_dir)
        self.model = _build_model(meta["base_model"])
        self.model.load_state_dict(torch.load(ckpt_dir / "model.pt", map_location="cpu"))
        self.model.to(self.device).eval()
        self.max_length, self.batch_size = max_length, batch_size

    def predict(self, pairs: list[ClaimEvidencePair]) -> list[AlignmentPrediction]:
        import torch

        out = []
        for i in range(0, len(pairs), self.batch_size):
            b = pairs[i : i + self.batch_size]
            enc = self.tok([p.evidence_text for p in b], [p.claim_text for p in b], truncation="only_first",
                           max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                logits, reg = self.model(**enc)
            probs = torch.softmax(logits, -1).cpu().numpy()
            for p, pr, r in zip(b, probs, reg.cpu().numpy()):
                lab = LABELS[int(pr.argmax())]
                out.append(self._pred(p, label=lab, probabilities=dict(zip(LABELS, map(float, pr))),
                                      alignment_score=None if lab == "insufficient" else float(r),
                                      confidence=float(pr.max())))
        return out
