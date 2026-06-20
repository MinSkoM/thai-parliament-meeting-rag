"""
validate_system.py — End-to-end validation of the 3-Tier Hybrid RAG pipeline.

Evaluates the held-out validation split (10% of documents, doc-stratified —
zero leakage) through the exact production flow:

  TIER 1  7B classifier   → category per query (overview/analytical/list/factual)
  TIER 2  BGE-M3 + BM25    → dynamic top_k retrieval (RRF k=60)
  TIER 3  32B AWQ (vLLM)   → query-focused abstractive answer

Metrics
-------
  IoU     (20%) — |pred_refs ∩ gold_refs| / |pred_refs ∪ gold_refs|
  ROUGE-L (35%) — LCS F1 between predicted and reference answer
  SS      (45%) — BGE-M3 cosine(predicted, reference)   [encoder reused from searcher]

Final weighted score:
  Score = 0.45 × SS + 0.35 × ROUGE-L + 0.20 × IoU

Usage
-----
  python validate_system.py
  python validate_system.py --save-results logs/validation_results.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

try:
    from rouge_score import rouge_scorer as _rs
except ImportError:
    logger.error("rouge-score not installed.  Run: pip install rouge-score")
    sys.exit(1)

try:
    from src.data_prep import ParliamentDataPrep
    from src.inference import (
        ParliamentInferencePipeline,
        CATEGORIES,
        _valid_model_dir,
        _QWEN32_LOCAL, _QWEN32_HF, _QWEN7_LOCAL, _BGE_LOCAL,
    )
except ImportError as exc:
    logger.error(
        "Cannot import project modules: %s\n"
        "Ensure PYTHONPATH includes the project root.", exc,
    )
    sys.exit(1)

# Score weights
W_SS, W_RL, W_IOU = 0.45, 0.35, 0.20


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

# Thai numeral → Arabic numeral normalisation (gold answers use Arabic; the
# model sometimes emits Thai digits — normalise both sides for a fair metric).
_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

# ---------------------------------------------------------------------------
# CRITICAL: rouge_score's DEFAULT tokenizer does `re.sub(r"[^a-z0-9]+", " ")`,
# which STRIPS ALL THAI CHARACTERS. Feeding it PyThaiNLP-tokenised Thai is
# useless because it re-tokenises and deletes every Thai word — so ROUGE-L was
# silently measuring only ASCII/number overlap (e.g. RL=1.0 from matching "33",
# RL=0.0 on two IDENTICAL pure-Thai answers). We MUST pass a whitespace tokenizer
# that preserves the PyThaiNLP word tokens we already produced.
class _WhitespaceTokenizer:
    """Keeps pre-tokenised (PyThaiNLP) words; no Thai-stripping, no stemming."""
    def tokenize(self, text: str) -> list[str]:
        return text.split()


# Module-level ROUGE scorer (reused; avoids re-instantiation per call).
_ROUGE = _rs.RougeScorer(["rougeL"], use_stemmer=False, tokenizer=_WhitespaceTokenizer())


def _normalize(text: str) -> str:
    """Normalise Thai digits to Arabic and collapse redundant whitespace."""
    return " ".join(text.translate(_THAI_DIGITS).split())


def _thai_tokenize(text: str) -> str:
    """
    Whitespace-join PyThaiNLP word tokens so ROUGE-L can compute a meaningful
    LCS.  Thai has no inter-word spaces — without this, ROUGE-L sees the whole
    sentence as ~1 token and scores ~0 even on near-identical text.
    """
    from pythainlp.tokenize import word_tokenize
    return " ".join(word_tokenize(_normalize(text), engine="newmm", keep_whitespace=False))


def compute_iou(predicted: list[str], expected: list[str]) -> float:
    p, e = set(predicted), set(expected)
    if not p and not e:
        return 1.0
    if not p or not e:
        return 0.0
    return len(p & e) / len(p | e)


def compute_rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 on PyThaiNLP-tokenised, digit-normalised Thai text."""
    pred = _thai_tokenize(prediction)
    ref  = _thai_tokenize(reference)
    return _ROUGE.score(ref, pred)["rougeL"].fmeasure


def compute_semantic_similarities(
    encoder, predictions: list[str], references: list[str], batch_size: int = 32
) -> list[float]:
    """Cosine similarity using the BGE-M3 encoder REUSED from the searcher."""
    logger.info("Encoding %d prediction/reference pairs for SS …", len(predictions))
    # Digit-normalise so numeral format does not depress semantic similarity.
    pred_norm = [_normalize(p) for p in predictions]
    ref_norm  = [_normalize(r) for r in references]
    pred_embs = encoder.encode(
        pred_norm, batch_size=batch_size,
        normalize_embeddings=True, show_progress_bar=True,
    )
    ref_embs = encoder.encode(
        ref_norm, batch_size=batch_size,
        normalize_embeddings=True, show_progress_bar=True,
    )
    return [float(p @ r) for p, r in zip(pred_embs, ref_embs)]


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

_W = 70


def print_report(metrics: list[dict]) -> float:
    """Print the formatted evaluation report. Returns the final weighted score."""
    ious  = [m["iou"]        for m in metrics]
    rls   = [m["rouge_l"]    for m in metrics]
    sss   = [m["ss"]         for m in metrics]
    types = [m["query_type"] for m in metrics]

    mean_iou = float(np.mean(ious))
    mean_rl  = float(np.mean(rls))
    mean_ss  = float(np.mean(sss))
    score    = W_SS * mean_ss + W_RL * mean_rl + W_IOU * mean_iou

    bar = "═" * _W
    print(f"\n{bar}")
    print(f"{'PARLIAMENT RAG — 3-TIER VALIDATION RESULTS':^{_W}}")
    print(bar)
    print(f"  Queries evaluated : {len(metrics)}\n")

    print(f"  {'METRIC':<26}{'MEAN':>8}{'MIN':>9}{'MAX':>9}{'WEIGHT':>9}")
    print(f"  {'-'*26}{'-'*8}{'-'*9}{'-'*9}{'-'*9}")
    print(f"  {'Semantic Similarity (SS)':<26}{mean_ss:>8.4f}{min(sss):>9.4f}{max(sss):>9.4f}{W_SS*100:>8.0f}%")
    print(f"  {'ROUGE-L (RL)':<26}{mean_rl:>8.4f}{min(rls):>9.4f}{max(rls):>9.4f}{W_RL*100:>8.0f}%")
    print(f"  {'IoU (retrieval)':<26}{mean_iou:>8.4f}{min(ious):>9.4f}{max(ious):>9.4f}{W_IOU*100:>8.0f}%")
    print()

    print(f"  {'-'*(_W-2)}")
    print("  Weighted Score:")
    print(f"    Score = {W_SS} × SS + {W_RL} × RL + {W_IOU} × IoU")
    print(f"          = {W_SS} × {mean_ss:.4f} + {W_RL} × {mean_rl:.4f} + {W_IOU} × {mean_iou:.4f}")
    print(f"          = {W_SS*mean_ss:.4f} + {W_RL*mean_rl:.4f} + {W_IOU*mean_iou:.4f}")
    print()
    inner = _W - 4
    print(f"  ┌{'─'*inner}┐")
    print(f"  │{'FINAL SCORE':^{inner}}│")
    print(f"  │{f'{score:.4f}':^{inner}}│")
    print(f"  └{'─'*inner}┘")

    # ---- Stratified by category (overview / analytical / list / factual) ----
    print(f"\n  Per-category breakdown:")
    print(f"  {'CATEGORY':<14}{'N':>5}{'SS':>9}{'RL':>9}{'IoU':>9}{'SCORE':>9}")
    print(f"  {'-'*14}{'-'*5}{'-'*9}{'-'*9}{'-'*9}{'-'*9}")
    for cat in CATEGORIES:
        idx = [i for i, t in enumerate(types) if t == cat]
        if not idx:
            print(f"  {cat:<14}{0:>5}{'—':>9}{'—':>9}{'—':>9}{'—':>9}")
            continue
        c_ss  = float(np.mean([sss[i]  for i in idx]))
        c_rl  = float(np.mean([rls[i]  for i in idx]))
        c_iou = float(np.mean([ious[i] for i in idx]))
        c_sc  = W_SS * c_ss + W_RL * c_rl + W_IOU * c_iou
        print(f"  {cat:<14}{len(idx):>5}{c_ss:>9.4f}{c_rl:>9.4f}{c_iou:>9.4f}{c_sc:>9.4f}")

    print(f"{bar}\n")
    return score


# ---------------------------------------------------------------------------
# Validation routine
# ---------------------------------------------------------------------------

def run_validation(args: argparse.Namespace) -> None:
    t0 = time.time()

    # ── 1. Validation split ───────────────────────────────────────────────
    logger.info("Loading dataset from %s …", args.data)
    prep = ParliamentDataPrep(args.data)
    _, val_queries = prep.train_val_split()
    logger.info("Validation split: %d queries", len(val_queries))
    if not val_queries:
        logger.error("Validation split is empty — check train_set.json.")
        sys.exit(1)

    gt: dict[str, dict] = {}
    for q in val_queries:
        doc_id = q["doc_id"]
        expected_para_ids = [r.split(f"{doc_id}_", 1)[1] for r in q["expected_refs"]]
        gt[q["query_id"]] = {
            "expected_para_ids": expected_para_ids,
            "abstractive":       q["abstractive"],
        }

    queries_input = [
        {"query_id": q["query_id"], "doc_id": q["doc_id"], "query": q["query"]}
        for q in val_queries
    ]

    # ── 2. Pipeline (vLLM not yet loaded) ─────────────────────────────────
    pipeline = ParliamentInferencePipeline(
        model_path=args.model,
        index_dir=args.index,
        config_path=args.config,
        classifier_path=args.classifier,
        embedding_model=args.embedding_model,
        device=args.device,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        quantization=args.quantization,
        dtype=args.dtype,
        context_window=args.context_window,
        adaptive_retrieval=args.adaptive,
        drop_ratio=args.drop_ratio,
        refine=not args.no_refine,
    )

    # ── 3. TIER 1 — classify (loads + frees 7B) ───────────────────────────
    categories = pipeline.classify_queries(queries_input)

    # ── 4. TIER 2+3 — retrieve + generate ─────────────────────────────────
    results = pipeline.predict_batch(
        queries_list=queries_input,
        categories=categories,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
    )

    # ── 5. IoU + ROUGE-L per query ────────────────────────────────────────
    logger.info("Computing IoU and ROUGE-L …")
    metrics: list[dict] = []
    predictions, references = [], []
    for res in results:
        info = gt[res["ID"]]
        metrics.append({
            "query_id":   res["ID"],
            "query_type": res["query_type"],
            "iou":        compute_iou(res["refs"], info["expected_para_ids"]),
            "rouge_l":    compute_rouge_l(res["answer"], info["abstractive"]),
            "ss":         0.0,
        })
        predictions.append(res["answer"])
        references.append(info["abstractive"])

    # ── 6. SS — reuse BGE-M3 encoder from the searcher ────────────────────
    encoder = pipeline.searcher._get_encoder()
    for m, ss in zip(metrics, compute_semantic_similarities(encoder, predictions, references)):
        m["ss"] = ss

    # ── 7. Report ─────────────────────────────────────────────────────────
    score = print_report(metrics)
    elapsed = time.time() - t0
    logger.info("Validation done in %.1f s (%.2f s/query)", elapsed, elapsed / len(results))

    # ── 8. Dump structured results ────────────────────────────────────────
    out_path = Path(args.save_results)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Per-category aggregates
    cat_summary: dict[str, dict] = {}
    for cat in CATEGORIES:
        idx = [i for i, m in enumerate(metrics) if m["query_type"] == cat]
        if not idx:
            continue
        cat_summary[cat] = {
            "n":       len(idx),
            "ss":      float(np.mean([metrics[i]["ss"]      for i in idx])),
            "rouge_l": float(np.mean([metrics[i]["rouge_l"] for i in idx])),
            "iou":     float(np.mean([metrics[i]["iou"]     for i in idx])),
        }

    payload = {
        "summary": {
            "n_queries":    len(metrics),
            "mean_ss":      float(np.mean([m["ss"]      for m in metrics])),
            "mean_rouge_l": float(np.mean([m["rouge_l"] for m in metrics])),
            "mean_iou":     float(np.mean([m["iou"]     for m in metrics])),
            "score":        score,
            "weights":      {"SS": W_SS, "RL": W_RL, "IoU": W_IOU},
        },
        "per_category": cat_summary,
        "per_query":    metrics,
        "predictions": [
            {"ID": r["ID"], "query_type": r["query_type"],
             "refs": r["refs"], "answer": r["answer"]}
            for r in results
        ],
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info("Structured results saved to %s", out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="3-Tier RAG validation — Score = 0.45×SS + 0.35×RL + 0.20×IoU"
    )
    parser.add_argument("--data",   default="data/train_set.json")
    _m32 = _QWEN32_LOCAL if _valid_model_dir(_QWEN32_LOCAL) else _QWEN32_HF
    parser.add_argument("--model",      default=_m32)
    parser.add_argument("--classifier", default=_QWEN7_LOCAL)
    parser.add_argument("--index",  default="data/index")
    parser.add_argument("--config", default="retrieval_config.json")
    _bge = _BGE_LOCAL if _valid_model_dir(_BGE_LOCAL) else "BAAI/bge-m3"
    parser.add_argument("--embedding-model", default=_bge)
    parser.add_argument("--device",        default="cuda")
    parser.add_argument("--gpu-mem",       type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int,   default=8192)
    parser.add_argument("--quantization", default="awq",
                        help="vLLM quantization mode: awq for qwen32b_awq, none for merged/full-precision models")
    parser.add_argument("--dtype", default="float16",
                        help="vLLM dtype, e.g. float16 for AWQ or bfloat16 for merged 7B")
    parser.add_argument("--temperature",   type=float, default=0.2)
    parser.add_argument("--top-p",         type=float, default=0.95)
    parser.add_argument("--rep-penalty",   type=float, default=1.05)
    parser.add_argument("--context-window", type=int, default=1,
                        help="± neighbour paras added to the generation prompt (0=off)")
    parser.add_argument("--adaptive", action="store_true",
                        help="Enable adaptive RRF score-gap cutoff (no-op at k=60; off by default)")
    parser.add_argument("--drop-ratio", type=float, default=0.70,
                        help="Adaptive cutoff sensitivity (keep while score >= ratio × prev)")
    parser.add_argument("--no-refine", action="store_true",
                        help="Disable gold-standard ref refinement (header-shift + block-fill)")
    parser.add_argument("--save-results",  default="logs/validation_results.json")
    args = parser.parse_args()

    run_validation(args)


if __name__ == "__main__":
    main()
