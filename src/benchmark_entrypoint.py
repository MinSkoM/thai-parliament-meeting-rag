from __future__ import annotations

import csv
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from src.data_prep import ParliamentDataPrep
from src.inference import ParliamentInferencePipeline
from src.retrieval import ParliamentHybridSearch


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _progress(percent: int) -> None:
    progress_bin = os.environ.get("BENCHMARK_PROGRESS_BIN", "/benchmark_lib/progress")
    try:
        subprocess.run([progress_bin, str(percent)], check=False)
    except Exception as exc:  # pragma: no cover - progress must never fail the job
        logger.warning("Progress update failed (%s): %s", percent, exc)


def _resolve_input() -> Path:
    input_root = Path(os.environ.get("BENCHMARK_INPUT_ROOT", "/model/test"))
    for name in ("test.json", "train_set.json"):
        candidate = input_root / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No test.json/train_set.json found under {input_root}")


def _resolve_model_path(name: str, default: str) -> str:
    value = os.environ.get(name, default)
    return value


def _build_index(data_path: Path, index_dir: Path, embedding_model: str, device: str) -> None:
    prep = ParliamentDataPrep(data_path)
    corpus = prep.build_search_corpus()
    searcher = ParliamentHybridSearch(embedding_model=embedding_model, device=device)
    searcher.build_index(corpus)
    searcher.save(index_dir)


def _write_submission_csv(results: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "abstractive", "refs"])
        writer.writeheader()
        for row in results:
            refs = row.get("refs") or []
            writer.writerow(
                {
                    "ID": row["ID"],
                    "abstractive": row.get("answer", ""),
                    "refs": ",".join(refs),
                }
            )


def _load_benchmark_queries(data_path: Path) -> list[dict[str, str]]:
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    queries = []
    for item in raw.get("queries", []):
        query_id = item.get("ID") or item.get("query_id") or item.get("id")
        doc_id = item.get("doc_id") or item.get("document_id")
        query = item.get("query") or item.get("question")
        if not query_id or not doc_id or not query:
            raise ValueError(f"Invalid query item in {data_path}: {item}")
        queries.append({"query_id": query_id, "doc_id": doc_id, "query": query})
    if not queries:
        raise ValueError(f"No queries found in {data_path}")
    return queries


def main() -> None:
    data_path = _resolve_input()
    output_root = Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/result"))
    output_csv = output_root / "submission.csv"
    index_dir = Path(os.environ.get("BENCHMARK_INDEX_DIR", "/tmp/parliament_index"))

    device = os.environ.get("PARLIAMENT_DEVICE", "cuda")
    model_path = _resolve_model_path("PARLIAMENT_32B_MODEL", "/app/models/qwen32b_awq")
    classifier_path = _resolve_model_path("PARLIAMENT_CLASSIFIER_MODEL", "/app/models/qwen7b-parliament-merged")
    embedding_model = _resolve_model_path("PARLIAMENT_EMBEDDING_MODEL", "/app/models/bge-m3")
    config_path = os.environ.get("PARLIAMENT_RETRIEVAL_CONFIG", "/app/retrieval_config.json")

    gpu_mem = float(os.environ.get("PARLIAMENT_GPU_MEM", "0.80"))
    max_model_len = int(os.environ.get("PARLIAMENT_MAX_MODEL_LEN", "8192"))
    temperature = float(os.environ.get("PARLIAMENT_TEMPERATURE", "0.2"))
    top_p = float(os.environ.get("PARLIAMENT_TOP_P", "0.95"))
    rep_penalty = float(os.environ.get("PARLIAMENT_REP_PENALTY", "1.05"))
    context_window = int(os.environ.get("PARLIAMENT_CONTEXT_WINDOW", "1"))
    drop_ratio = float(os.environ.get("PARLIAMENT_DROP_RATIO", "0.70"))
    adaptive = os.environ.get("PARLIAMENT_ADAPTIVE", "0").strip().lower() in {"1", "true", "yes", "on"}

    logger.info("Benchmark input : %s", data_path)
    logger.info("Benchmark output: %s", output_csv)
    _progress(0)

    logger.info("Building retrieval index from benchmark input …")
    _build_index(data_path, index_dir, embedding_model, device)
    _progress(20)

    queries = _load_benchmark_queries(data_path)
    logger.info("Loaded %d benchmark queries", len(queries))
    _progress(30)

    pipeline = ParliamentInferencePipeline(
        model_path=model_path,
        index_dir=str(index_dir),
        config_path=config_path if Path(config_path).exists() else None,
        classifier_path=classifier_path,
        embedding_model=embedding_model,
        device=device,
        gpu_memory_utilization=gpu_mem,
        max_model_len=max_model_len,
        context_window=context_window,
        adaptive_retrieval=adaptive,
        drop_ratio=drop_ratio,
        refine=True,
    )
    results = pipeline.predict_batch(
        queries_list=queries,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=rep_penalty,
    )
    _progress(95)

    _write_submission_csv(results, output_csv)
    logger.info("Submission CSV written to %s (%d rows)", output_csv, len(results))
    _progress(100)


if __name__ == "__main__":
    main()
