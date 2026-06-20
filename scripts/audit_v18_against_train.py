from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


THAI_SENT_SPLIT = re.compile(r"(?<=[.!?。])\s+|\n+")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _word_count(text: str) -> int:
    return len(re.findall(r"[\wก-๙A-Za-z0-9.%-]+", text or ""))


def _sent_count(text: str) -> int:
    chunks = [c.strip() for c in THAI_SENT_SPLIT.split(text or "") if c.strip()]
    if not chunks and (text or "").strip():
        return 1
    return len(chunks)


def _is_list_query(query: str) -> bool:
    return any(
        cue in query
        for cue in (
            "อะไรบ้าง",
            "ใดบ้าง",
            "มีอะไรบ้าง",
            "เรื่องใดบ้าง",
            "หน่วยงานใดบ้าง",
            "สินค้าใดบ้าง",
            "มาตรการใดบ้าง",
            "แนวทางใดบ้าง",
            "ประกอบด้วย",
            "รายชื่อ",
            "ใครบ้าง",
            "ผู้ใดบ้าง",
        )
    )


def _is_person_roster_query(query: str) -> bool:
    return (
        any(
            cue in query
            for cue in (
                "ใครบ้าง",
                "ผู้ใดบ้าง",
                "ประกอบด้วยใครบ้าง",
                "แต่งตั้งใครบ้าง",
                "ใครได้รับแต่งตั้ง",
                "มีรายนาม",
                "รายนามดังต่อไปนี้",
            )
        )
        or ("ได้รับแต่งตั้ง" in query and "บ้าง" in query)
    ) and "พ้นจากตำแหน่ง" not in query


def _intent_from_query(query: str) -> str:
    if _is_list_query(query):
        return "list_like"
    if any(cue in query for cue in ("เพราะเหตุใด", "ทำไม", "สาเหตุ", "เหตุใด", "ผลกระทบ", "อย่างไร")):
        return "analytical_like"
    if any(cue in query for cue in ("ที่ใด", "เมื่อใด", "เวลาใด", "กี่", "เท่าไหร่", "เท่าใด", "คืออะไร", "ใคร")):
        return "factual_like"
    return "other"


def _bucket_failure(row: dict[str, Any]) -> str | None:
    iou = row["iou"]
    rouge_l = row["rouge_l"]
    ss = row["ss"]
    if iou >= 0.7 and rouge_l < 0.30:
        return "high_iou_low_rouge"
    if iou < 0.20 and ss >= 0.80:
        return "low_iou_high_ss"
    if iou < 0.20:
        return "zero_or_low_iou"
    return None


def _quantiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {"n": 0, "mean": 0.0, "median": 0.0, "p75": 0.0, "p90": 0.0}
    ordered = sorted(values)
    def pct(p: float) -> float:
        idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * p)))
        return float(ordered[idx])
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 2),
        "median": float(statistics.median(values)),
        "p75": pct(0.75),
        "p90": pct(0.90),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train_set.json")
    parser.add_argument("--validation", default="logs/validation_results_v18.json")
    parser.add_argument("--output", default="logs/v18_train_audit.json")
    args = parser.parse_args()

    train = _load_json(Path(args.train))
    validation = _load_json(Path(args.validation))
    train_queries = train["queries"]
    gold_by_id = {q["ID"]: q for q in train_queries}
    pred_by_id = {p["ID"]: p for p in validation.get("predictions", [])}

    validation_rows: list[dict[str, Any]] = []
    failures: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in validation["per_query"]:
        qid = row["query_id"]
        gold = gold_by_id[qid]
        pred = pred_by_id.get(qid, {})
        merged = {
            **row,
            "query": gold["query"],
            "gold_refs": gold["refs"],
            "pred_refs": pred.get("refs", []),
            "gold_answer": gold["abstractive"],
            "pred_answer": pred.get("answer", ""),
            "gold_ref_len": len(gold["refs"]),
            "pred_ref_len": len(pred.get("refs", [])),
            "train_intent": _intent_from_query(gold["query"]),
            "person_roster": _is_person_roster_query(gold["query"]),
        }
        validation_rows.append(merged)
        bucket = _bucket_failure(merged)
        if bucket:
            failures[bucket].append(merged)

    train_global: dict[str, Any] = {}
    by_intent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in train_queries:
        by_intent[_intent_from_query(q["query"])].append(q)

    train_global["total_queries"] = len(train_queries)
    train_global["intent_counts"] = {k: len(v) for k, v in sorted(by_intent.items())}
    train_global["answer_lengths_by_intent"] = {}
    for intent, items in sorted(by_intent.items()):
        train_global["answer_lengths_by_intent"][intent] = {
            "word_count": _quantiles([_word_count(q["abstractive"]) for q in items]),
            "sentence_count": _quantiles([_sent_count(q["abstractive"]) for q in items]),
            "ref_count": _quantiles([len(q["refs"]) for q in items]),
        }

    roster_items = [q for q in train_queries if _is_person_roster_query(q["query"])]
    train_global["person_roster"] = {
        "n": len(roster_items),
        "ref_count": _quantiles([len(q["refs"]) for q in roster_items]),
        "comma_or_and_answers": sum(("," in q["abstractive"] or " และ" in q["abstractive"]) for q in roster_items),
        "numbered_answers": sum(bool(re.search(r"[๑๒๓๔๕๖๗๘๙1-9][.)]", q["abstractive"])) for q in roster_items),
        "role_term_answers": sum(any(term in q["abstractive"] for term in ("ประธาน", "รองประธาน", "เลขานุการ", "โฆษก", "ตำแหน่ง")) for q in roster_items),
        "examples": [
            {
                "ID": q["ID"],
                "refs": q["refs"],
                "query": q["query"],
                "answer": q["abstractive"][:260],
            }
            for q in roster_items[:12]
        ],
    }

    anchor_counter = Counter()
    for q in train_queries:
        text = q["query"] + "\n" + q["abstractive"]
        for anchor in (
            "ระเบียบวาระที่",
            "วาระที่",
            "มติ",
            "ที่ประชุมมีมติ",
            "ข้อสังเกต",
            "ข้อเสนอแนะ",
            "หน่วยงาน",
            "ใครบ้าง",
            "อย่างไร",
            "เพราะ",
            "เนื่องจาก",
            "ไม่ได้รับผลกระทบ",
            "ร้อยละ",
            "มาตรฐาน",
        ):
            if anchor in text:
                anchor_counter[anchor] += 1
    train_global["anchor_counts"] = dict(anchor_counter.most_common())

    output = {
        "summary": validation["summary"],
        "per_category": validation["per_category"],
        "failure_counts": {k: len(v) for k, v in failures.items()},
        "failure_ids": {k: [r["query_id"] for r in v] for k, v in failures.items()},
        "failure_examples": {
            k: [
                {
                    "ID": r["query_id"],
                    "query_type": r["query_type"],
                    "iou": r["iou"],
                    "rouge_l": r["rouge_l"],
                    "ss": r["ss"],
                    "query": r["query"],
                    "gold_refs": r["gold_refs"],
                    "pred_refs": r["pred_refs"],
                    "gold_answer": r["gold_answer"][:260],
                    "pred_answer": r["pred_answer"][:260],
                }
                for r in v[:20]
            ]
            for k, v in failures.items()
        },
        "train_global": train_global,
    }
    Path(args.output).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("SUMMARY", output["summary"])
    print("PER_CATEGORY", output["per_category"])
    print("FAILURE_COUNTS", output["failure_counts"])
    for name, ids in output["failure_ids"].items():
        print(name, len(ids), ids[:40])
    print("TRAIN_INTENT_COUNTS", train_global["intent_counts"])
    print("TRAIN_PERSON_ROSTER", train_global["person_roster"])
    print("TRAIN_ANSWER_LENGTHS", json.dumps(train_global["answer_lengths_by_intent"], ensure_ascii=False))
    print("WROTE", args.output)


if __name__ == "__main__":
    main()
