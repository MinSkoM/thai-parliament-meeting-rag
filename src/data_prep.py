"""
data_prep.py — Three preparation pipelines for the Thai Parliament dataset.

Pipelines
---------
1. build_search_corpus()   — flat list of para dicts for BM25 / embedding indexing
2. build_eval_set()        — query/ref pairs with optional 90/10 train-val split
3. build_fine_tune_dataset()— ChatML-formatted SFT JSONL for Typhoon/Qwen SFTTrainer
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "คุณเป็นผู้ช่วยสรุปการประชุมรัฐสภาไทยที่มีความเชี่ยวชาญสูง "
    "กรุณาสรุปสาระสำคัญของการประชุมจากข้อความที่ให้มาอย่างครบถ้วนและกระชับ "
    "โดยใช้ภาษาราชการที่เป็นทางการ"
)

USER_TEMPLATE = (
    "จากข้อความการประชุมรัฐสภาไทยต่อไปนี้:\n\n"
    "{context}\n\n"
    "คำถาม: {query}\n\n"
    "กรุณาเขียนบทสรุปเชิงนามธรรม (abstractive summary) ที่ครอบคลุมสาระสำคัญ"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _para_sort_key(para_id: str) -> tuple[int, ...]:
    """Natural sort key: 'P1' → (1,), 'P10' → (10,), 'P2' → (2,)."""
    nums = re.findall(r"\d+", para_id)
    return tuple(int(n) for n in nums) if nums else (0,)


def _unique_key(doc_id: str, para_id: str) -> str:
    return f"{doc_id}_{para_id}"


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ParliamentDataPrep:
    """
    Loads train_set.json and exposes the three data-preparation pipelines.

    Parameters
    ----------
    data_path : str | Path
        Path to train_set.json.
    """

    def __init__(self, data_path: str | Path) -> None:
        self.data_path = Path(data_path)
        logger.info("Loading dataset from %s", self.data_path)
        with self.data_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        self.documents: list[dict] = raw["docs"]
        logger.info("Loaded %d documents", len(self.documents))

        # Queries live at the TOP LEVEL of the JSON as raw["queries"],
        # NOT nested inside each document. Each query carries its own doc_id.
        self.queries: list[dict] = raw.get("queries", [])
        if not self.queries:
            logger.warning(
                "No top-level 'queries' key found in %s — "
                "eval set and fine-tune dataset will be empty.",
                self.data_path,
            )
        logger.info("Loaded %d queries", len(self.queries))

        # Pre-build lookup: (doc_id, para_id) → text
        self._para_lookup: dict[str, str] = {}
        for doc in self.documents:
            doc_id = doc["doc_id"]
            for para in doc["paragraphs"]:
                key = _unique_key(doc_id, para["para_id"])
                self._para_lookup[key] = para["text"]

    # ------------------------------------------------------------------
    # Pipeline 1 — Search corpus
    # ------------------------------------------------------------------

    def build_search_corpus(self) -> list[dict[str, str]]:
        """
        Flatten all paragraphs into a list of dicts suitable for indexing.

        Returns
        -------
        list of {"key": str, "doc_id": str, "para_id": str, "text": str}
        """
        corpus: list[dict[str, str]] = []
        for doc in self.documents:
            doc_id = doc["doc_id"]
            for para in doc["paragraphs"]:
                corpus.append(
                    {
                        "key": _unique_key(doc_id, para["para_id"]),
                        "doc_id": doc_id,
                        "para_id": para["para_id"],
                        "text": para["text"],
                    }
                )
        logger.info("Search corpus: %d paragraphs", len(corpus))
        return corpus

    # ------------------------------------------------------------------
    # Pipeline 2 — Evaluation set
    # ------------------------------------------------------------------

    def build_eval_set(self) -> list[dict[str, Any]]:
        """
        Extract all queries with their expected reference keys.

        Returns
        -------
        list of {
            "query_id": str,
            "doc_id": str,
            "query": str,
            "expected_refs": list[str],   # unique keys  doc_id_para_id
            "abstractive": str,
        }
        """
        # Queries are stored at the top level (self.queries), each carrying
        # their own doc_id. They are NOT nested inside the document objects.
        eval_set: list[dict[str, Any]] = []
        for q in self.queries:
            doc_id = q["doc_id"]
            expected_refs = [_unique_key(doc_id, ref) for ref in q["refs"]]
            eval_set.append(
                {
                    "query_id": q["ID"],
                    "doc_id": doc_id,
                    "query": q["query"],
                    "expected_refs": expected_refs,
                    "abstractive": q["abstractive"],
                }
            )
        logger.info("Eval set: %d queries", len(eval_set))
        return eval_set

    def train_val_split(
        self, seed: int = 42, val_ratio: float = 0.10
    ) -> tuple[list[dict], list[dict]]:
        """
        Return (train_queries, val_queries) with a reproducible 90/10 split.
        The split is stratified at the document level so every document's
        queries go entirely to one split — avoids leakage.
        """
        rng = np.random.default_rng(seed)
        eval_set = self.build_eval_set()

        # Group by doc_id
        from collections import defaultdict

        by_doc: dict[str, list] = defaultdict(list)
        for item in eval_set:
            by_doc[item["doc_id"]].append(item)

        doc_ids = list(by_doc.keys())
        rng.shuffle(doc_ids)
        n_val = max(1, round(len(doc_ids) * val_ratio))
        val_docs = set(doc_ids[:n_val])

        train_queries, val_queries = [], []
        for item in eval_set:
            if item["doc_id"] in val_docs:
                val_queries.append(item)
            else:
                train_queries.append(item)

        logger.info(
            "Train/val split: %d train queries, %d val queries",
            len(train_queries),
            len(val_queries),
        )
        return train_queries, val_queries

    # ------------------------------------------------------------------
    # Pipeline 3 — Fine-tuning dataset
    # ------------------------------------------------------------------

    def build_fine_tune_dataset(self, output_path: str | Path) -> Path:
        """
        Build a ChatML-formatted JSONL for SFTTrainer.

        Each example contains:
            messages: list of {role, content}
                - system
                - user   (context + query)
                - assistant (ground-truth abstractive summary)

        Paragraphs are sorted in chronological order (P1 → P2 → …) before
        merging so the LLM sees a coherent document flow.

        Parameters
        ----------
        output_path : str | Path
            Where to write the .jsonl file.

        Returns
        -------
        Path  — the written file path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        eval_set = self.build_eval_set()
        written = 0
        skipped = 0

        with output_path.open("w", encoding="utf-8") as fout:
            for item in eval_set:
                doc_id = item["doc_id"]

                # Gather texts for ref paragraphs, sorted chronologically
                ref_para_ids = [
                    key.split(f"{doc_id}_", 1)[1] for key in item["expected_refs"]
                ]
                ref_para_ids_sorted = sorted(ref_para_ids, key=_para_sort_key)

                para_texts: list[str] = []
                for para_id in ref_para_ids_sorted:
                    key = _unique_key(doc_id, para_id)
                    text = self._para_lookup.get(key)
                    if text is None:
                        logger.warning("Missing paragraph %s — skipping query %s", key, item["query_id"])
                        skipped += 1
                        break
                    para_texts.append(f"[{para_id}] {text}")
                else:
                    # Only executed when the for-loop completed without break
                    context = "\n\n".join(para_texts)

                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": USER_TEMPLATE.format(
                                context=context, query=item["query"]
                            ),
                        },
                        {"role": "assistant", "content": item["abstractive"]},
                    ]

                    fout.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
                    written += 1

        logger.info(
            "Fine-tune dataset written to %s — %d examples (%d skipped)",
            output_path,
            written,
            skipped,
        )
        return output_path


# ---------------------------------------------------------------------------
# CLI entry-point for quick sanity checks
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare parliament dataset")
    parser.add_argument("--data", default="data/train_set.json")
    parser.add_argument("--output", default="data/finetune_dataset.jsonl")
    args = parser.parse_args()

    prep = ParliamentDataPrep(args.data)
    corpus = prep.build_search_corpus()
    print(f"Corpus size: {len(corpus)}")

    train_q, val_q = prep.train_val_split()
    print(f"Train queries: {len(train_q)} | Val queries: {len(val_q)}")

    out = prep.build_fine_tune_dataset(args.output)
    print(f"Fine-tune dataset: {out}")
