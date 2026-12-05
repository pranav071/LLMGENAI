"""Build alignment methods from config and run them over candidate pairs (offline pipeline)."""

from __future__ import annotations

from modellens.alignment.base import AlignmentMethod
from modellens.providers import get_llm
from modellens.providers.factory import load_prompt
from modellens.schemas import AlignmentPrediction, ClaimEvidencePair
from modellens.storage import DataStore
from modellens.utils.io import read_json, write_json, write_jsonl
from modellens.utils.logging import get_logger

log = get_logger(__name__)


class MethodUnavailable(RuntimeError):
    pass


def build_method(cfg: dict, method: str, store: DataStore) -> AlignmentMethod:
    a = cfg["alignment"]
    if method == "embedding":
        from modellens.alignment.embedding_similarity import EmbeddingSimilarityAligner
        from modellens.retrieval.factory import make_embedder

        emb = make_embedder({**cfg, "retrieval": {**cfg["retrieval"], "dense": {**cfg["retrieval"]["dense"],
                                                                                "model": a["embedding"]["model"]}}})
        aligner = EmbeddingSimilarityAligner(emb)
        _apply_saved_calibration(store, aligner)
        return aligner
    if method == "nli":
        from modellens.alignment.nli import NLIAligner, NLIUnavailable

        last = None
        for name in (a["nli"]["model"], a["nli"].get("fallback_model")):
            if not name:
                continue
            try:
                aligner = NLIAligner(name, device=cfg.get("device", "auto"), batch_size=a["nli"]["batch_size"],
                                     max_length=a["nli"]["max_length"])
                _apply_saved_calibration(store, aligner)
                return aligner
            except NLIUnavailable as e:
                last = e
                log.warning("NLI checkpoint %s unavailable: %s", name, e)
        raise MethodUnavailable(f"no NLI checkpoint could be loaded: {last}")
    if method == "llm_judge":
        from modellens.alignment.llm_judge import LLMJudgeAligner

        llm = get_llm(cfg, "alignment_judge", strict=False)
        if llm is None:
            raise MethodUnavailable("LLM judge not configured (llm.alignment_judge.provider is rule_based)")
        return LLMJudgeAligner(llm, load_prompt(cfg, a["llm_judge"]["prompt"]),
                               {m.model_id: m.model_name for m in store.models},
                               max_retries=a["llm_judge"]["max_retries"], repeats=a["llm_judge"]["repeats"])
    if method == "finetuned":
        from modellens.alignment.finetune import FinetunedAligner

        ckpt = store.paths.checkpoints / "finetuned_deberta"
        if not (ckpt / "meta.json").exists():
            raise MethodUnavailable("no fine-tuned checkpoint (run `modellens finetune` first)")
        return FinetunedAligner(ckpt, device=cfg.get("device", "auto"))
    raise ValueError(f"unknown alignment method {method!r}")


def calibration_path(store: DataStore):
    return store.paths.predictions / "calibration.json"


def _apply_saved_calibration(store: DataStore, aligner) -> None:
    from modellens.alignment.calibration import LinearMap

    cal = read_json(calibration_path(store), {}).get(aligner.name)
    if not cal or cal.get("version") != aligner.version:
        return
    if "threshold" in cal:
        aligner.threshold = cal["threshold"]
    if "score_map" in cal:
        aligner.score_map = LinearMap(**cal["score_map"])


def save_calibration(store: DataStore, aligner, info: dict) -> None:
    path = calibration_path(store)
    data = read_json(path, {})
    data[aligner.name] = {**info, "version": aligner.version, "fitted_on": "dev split only"}
    write_json(path, data)


def run_alignment(cfg: dict, store: DataStore, methods: list[str], pairs: list[ClaimEvidencePair] | None = None,
                  calibrate: bool = True) -> dict[str, list[AlignmentPrediction]]:
    """Predict alignment for all candidate pairs with each method; saves alignment_<method>.jsonl.

    If adjudicated gold with a dev split exists, methods are calibrated on dev first.
    """
    pairs = pairs if pairs is not None else store.pairs
    gold = store.adjudicated_pairs()
    dev = [p for p in gold if p.split == "dev"]
    results: dict[str, list[AlignmentPrediction]] = {}
    for m in methods:
        try:
            aligner = build_method(cfg, m, store)
        except MethodUnavailable as e:
            log.warning("skipping %s: %s", m, e)
            continue
        if calibrate and dev and hasattr(aligner, "calibrate"):
            info = aligner.calibrate(dev)
            save_calibration(store, aligner, info)
            log.info("%s calibrated on %d dev pairs: %s", m, len(dev), info)
        preds = aligner.predict(pairs)
        write_jsonl(store.paths.predictions / f"alignment_{m}.jsonl", preds)
        results[m] = preds
        log.info("%s: %d predictions written", m, len(preds))
    return results
