from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


THAI_SENTENCE_SPLIT = re.compile(r"[.!?।]+|\n+")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def token_count(text: str) -> int:
    return len(re.findall(r"[\u0E00-\u0E7Fa-zA-Z0-9_.%]+", text or ""))


def sentence_count(text: str) -> int:
    parts = [p.strip() for p in THAI_SENTENCE_SPLIT.split(text or "") if p.strip()]
    return max(1, len(parts)) if (text or "").strip() else 0


def classify_query_shape(query: str) -> str:
    q = query or ""
    if any(cue in q for cue in ("โดยสรุป", "ภาพรวม", "สรุปภาพรวม", "สรุปการประชุม")):
        return "overview"
    if (
        any(cue in q for cue in ("ใครบ้าง", "ผู้ใดบ้าง", "ประกอบด้วยใครบ้าง", "แต่งตั้งใครบ้าง", "ใครได้รับแต่งตั้ง"))
        or ("ได้รับแต่งตั้ง" in q and "บ้าง" in q)
    ) and "พ้นจากตำแหน่ง" not in q:
        return "person_roster"
    if any(cue in q for cue in ("อะไรบ้าง", "ใดบ้าง", "มีอะไรบ้าง", "เรื่องใดบ้าง", "หน่วยงานใดบ้าง", "ประกอบด้วย", "รายชื่อ")):
        return "list"
    if any(cue in q for cue in ("เพราะเหตุใด", "ทำไม", "สาเหตุ", "เหตุใด", "ผลกระทบ", "อย่างไร")):
        return "analytical"
    if any(cue in q for cue in ("เท่าไหร่", "เท่าใด", "ร้อยละ", "อัตรา", "กี่", "เมื่อใด", "ที่ใด", "ใคร", "คืออะไร")):
        return "factual"
    return "other"


def mode_for_row(row: dict) -> str | None:
    iou = row["iou"]
    rl = row["rouge_l"]
    ss = row["ss"]
    if iou >= 0.7 and rl < 0.3:
        return "high_iou_low_rouge"
    if iou < 0.3 and ss >= 0.8:
        return "low_iou_high_ss"
    if iou < 0.2:
        return "zero_or_low_iou"
    return None


def refs_are_contiguous(refs: list[str]) -> bool:
    nums = []
    for ref in refs:
        match = re.search(r"(\d+)", str(ref))
        if match:
            nums.append(int(match.group(1)))
    return bool(nums) and max(nums) - min(nums) + 1 == len(set(nums))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train_set.json")
    parser.add_argument("--validation", default="logs/validation_results_v18.json")
    parser.add_argument("--out", default="logs/v18_error_audit.json")
    args = parser.parse_args()

    train = load_json(Path(args.train))
    validation = load_json(Path(args.validation))
    gold = {item["ID"]: item for item in train["queries"]}
    predictions = {item["ID"]: item for item in validation.get("predictions", [])}

    val_rows = []
    mode_counts = Counter()
    shape_by_mode: dict[str, Counter] = defaultdict(Counter)
    category_by_mode: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[dict]] = defaultdict(list)

    for row in validation["per_query"]:
        query_id = row["query_id"]
        item = gold[query_id]
        prediction = predictions.get(query_id, {})
        mode = mode_for_row(row)
        shape = classify_query_shape(item["query"])
        enriched = {
            **row,
            "mode": mode,
            "shape": shape,
            "query": item["query"],
            "gold_refs": item["refs"],
            "pred_refs": prediction.get("refs", []),
            "gold_answer": item["abstractive"],
            "pred_answer": prediction.get("answer", ""),
            "gold_tokens": token_count(item["abstractive"]),
            "pred_tokens": token_count(prediction.get("answer", "")),
        }
        val_rows.append(enriched)
        if mode:
            mode_counts[mode] += 1
            shape_by_mode[mode][shape] += 1
            category_by_mode[mode][row["query_type"]] += 1
            if len(examples[mode]) < 20:
                examples[mode].append(enriched)

    global_shapes = defaultdict(list)
    anchors = Counter()
    boundary_markers = Counter()
    for item in train["queries"]:
        query = item["query"]
        answer = item["abstractive"]
        shape = classify_query_shape(query)
        global_shapes[shape].append(
            {
                "id": item["ID"],
                "refs_len": len(item["refs"]),
                "contiguous": refs_are_contiguous(item["refs"]),
                "answer_tokens": token_count(answer),
                "answer_sentences": sentence_count(answer),
                "query": query,
            }
        )
        for cue in (
            "ระเบียบวาระที่",
            "วาระที่",
            "มติที่ประชุม",
            "ที่ประชุมมีมติ",
            "เห็นชอบ",
            "ข้อสังเกต",
            "ข้อเสนอแนะ",
            "หน่วยงานใดบ้าง",
            "ใครบ้าง",
            "อย่างไร",
            "เพราะเหตุใด",
            "ทำไม",
            "คืออะไร",
            "ร้อยละ",
            "จำนวน",
        ):
            if cue in query:
                anchors[cue] += 1
        for cue in ("ระเบียบวาระที่", "เรื่องอื่น ๆ", "เมื่อประชุมเป็นเวลาพอสมควรแล้ว", "มติที่ประชุม", "ที่ประชุมรับทราบ"):
            if cue in answer:
                boundary_markers[cue] += 1

    global_summary = {}
    for shape, rows in sorted(global_shapes.items()):
        global_summary[shape] = {
            "n": len(rows),
            "mean_refs": round(mean(r["refs_len"] for r in rows), 3),
            "median_refs": median(r["refs_len"] for r in rows),
            "contiguous_rate": round(sum(r["contiguous"] for r in rows) / len(rows), 3),
            "mean_answer_tokens": round(mean(r["answer_tokens"] for r in rows), 3),
            "median_answer_tokens": median(r["answer_tokens"] for r in rows),
            "median_answer_sentences": median(r["answer_sentences"] for r in rows),
        }

    report = {
        "validation_summary": validation["summary"],
        "validation_mode_counts": mode_counts,
        "shape_by_mode": {k: dict(v) for k, v in shape_by_mode.items()},
        "category_by_mode": {k: dict(v) for k, v in category_by_mode.items()},
        "global_shape_summary": global_summary,
        "global_anchor_counts": dict(anchors.most_common()),
        "answer_boundary_marker_counts": dict(boundary_markers.most_common()),
        "examples": examples,
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("VALIDATION SUMMARY", validation["summary"])
    print("\nMICRO FAILURE MODE COUNTS")
    for mode, count in mode_counts.most_common():
        print(f"{mode:22s} {count:3d} shapes={dict(shape_by_mode[mode])} cats={dict(category_by_mode[mode])}")
    print("\nGLOBAL TRAIN SHAPE SUMMARY")
    for shape, stats in global_summary.items():
        print(shape, stats)
    print("\nGLOBAL ANCHORS", dict(anchors.most_common(20)))
    print("\nEXAMPLES")
    for mode, rows in examples.items():
        print(f"\n[{mode}]")
        for row in rows[:10]:
            print(
                row["query_id"],
                row["query_type"],
                row["shape"],
                f"iou={row['iou']:.3f}",
                f"rl={row['rouge_l']:.3f}",
                f"ss={row['ss']:.3f}",
                "gt=", row["gold_refs"],
                "pred=", row["pred_refs"],
                "q=", row["query"][:100],
            )


if __name__ == "__main__":
    main()
