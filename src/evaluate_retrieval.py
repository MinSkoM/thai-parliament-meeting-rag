"""
evaluate_retrieval.py — Grid search over RRF thresholds to maximise IoU.

Usage
-----
python -m src.evaluate_retrieval \
    --data  data/train_set.json \
    --index data/index \
    [--rebuild]           # force re-index even if index/ exists
    [--config retrieval_config.json]

The best threshold is written to `retrieval_config.json` (or --config path)
so inference.py can load it without re-running this script.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.data_prep import ParliamentDataPrep
from src.retrieval import ParliamentHybridSearch, _valid_model_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# IoU metric
# ---------------------------------------------------------------------------

def iou_score(predicted: list[str], expected: list[str]) -> float:
    """
    Intersection over Union for two lists of para_ids.

    iou = |predicted ∩ expected| / |predicted ∪ expected|
    """
    p, e = set(predicted), set(expected)
    if not p and not e:
        return 1.0
    if not p or not e:
        return 0.0
    return len(p & e) / len(p | e)


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def grid_search_threshold(
    searcher: ParliamentHybridSearch,
    val_queries: list[dict],
    thresholds: list[float],
) -> tuple[float, float, dict[float, float]]:
    """
    Evaluate the retrieval system on val_queries across candidate thresholds.

    Returns
    -------
    (best_threshold, best_mean_iou, {threshold: mean_iou})
    """
    if not val_queries:
        raise ValueError(
            "val_queries is empty — train_set.json may have loaded 0 documents, "
            "or the 90/10 split produced no validation items. "
            "Check that 'docs' key exists and the file is not empty."
        )

    results: dict[float, float] = {}

    for threshold in tqdm(thresholds, desc="Grid search thresholds"):
        ious: list[float] = []
        for item in val_queries:
            pred_para_ids, _ = searcher.search(
                query=item["query"],
                doc_id=item["doc_id"],
                threshold=threshold,
            )
            # expected_refs are "doc_id_para_id" — extract para_id portion
            doc_id = item["doc_id"]
            expected_para_ids = [
                ref.split(f"{doc_id}_", 1)[1] for ref in item["expected_refs"]
            ]
            ious.append(iou_score(pred_para_ids, expected_para_ids))

        mean_iou = float(np.mean(ious)) if ious else float("nan")
        results[threshold] = mean_iou
        logger.info("  threshold=%.4f  mean_IoU=%.4f", threshold, mean_iou)

    best_threshold = max(results, key=results.__getitem__)
    best_iou = results[best_threshold]
    return best_threshold, best_iou, results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval threshold optimisation")
    parser.add_argument("--data", default="data/train_set.json", help="Path to train_set.json")
    parser.add_argument("--index", default="data/index", help="Directory for saved index")
    parser.add_argument("--rebuild", action="store_true", help="Force re-index")
    parser.add_argument(
        "--config",
        default="retrieval_config.json",
        help="Output path for best-threshold config",
    )
    _bge_local = "./models/bge-m3"
    _bge_default = _bge_local if _valid_model_dir(_bge_local) else "BAAI/bge-m3"
    parser.add_argument(
        "--embedding-model",
        default=_bge_default,
        help="Sentence-transformers model for dense retrieval",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device (cuda / cpu / mps)",
    )
    parser.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=None,
        help="Explicit threshold list. Defaults to a log-spaced grid [0.001, 0.05].",
    )
    args = parser.parse_args()

    # --- Data ---
    prep = ParliamentDataPrep(args.data)
    _, val_queries = prep.train_val_split()
    logger.info("Using %d validation queries", len(val_queries))

    # --- Index ---
    index_dir = Path(args.index)
    searcher = ParliamentHybridSearch(
        embedding_model=args.embedding_model, device=args.device
    )

    if not args.rebuild and (index_dir / "embeddings.npy").exists():
        logger.info("Loading pre-built index from %s", index_dir)
        searcher.load(index_dir)
    else:
        corpus = prep.build_search_corpus()
        searcher.build_index(corpus)
        searcher.save(index_dir)

    # --- Threshold grid ---
    if args.thresholds is not None:
        thresholds = sorted(set(args.thresholds))
    else:
        # 30 points log-spaced from 0.001 to 0.05 + a few coarser values
        thresholds = sorted(set(
            [round(v, 5) for v in np.logspace(-3, np.log10(0.05), 30).tolist()]
            + [0.005, 0.008, 0.010, 0.012, 0.015, 0.020, 0.025, 0.030]
        ))
        logger.info("Auto-generated %d threshold candidates", len(thresholds))

    # --- Grid search ---
    best_threshold, best_iou, all_results = grid_search_threshold(
        searcher, val_queries, thresholds
    )
    logger.info(
        "\n=== Best threshold: %.5f  (mean IoU = %.4f) ===",
        best_threshold,
        best_iou,
    )

    # --- Save config ---
    config = {
        "best_threshold": best_threshold,
        "best_mean_iou": best_iou,
        "embedding_model": args.embedding_model,
        "all_results": {str(k): v for k, v in sorted(all_results.items())},
    }
    config_path = Path(args.config)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    logger.info("Config saved to %s", config_path)


if __name__ == "__main__":
    main()
