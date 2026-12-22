"""Create deterministic 24-train / 6-val business split plus a balanced 60-question val_smoke subset."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from datamate.config import load_config, resolve_data_root
from datamate.core.hygiene import get_split_paths

# Stratified 6 validation businesses covering all industries, file formats (CSV flat,
# CSV relational, XLSX multi-sheet/mojibake, SQLite), and all 8 answer types:
# - biz_106: Cafe (119 Qs, 10 XLSX, unans=7, table=5, bool=1)
# - biz_114: VLXD (40 Qs, flat CSV)
# - biz_118: VLXD (118 Qs, 7 XLSX + mojibake duplicates, unans=6)
# - biz_122: Pharmacy (118 Qs, 9 XLSX, unans=4, bool=2)
# - biz_123: Pharmacy (118 Qs, SQLite 17 tables, unans=2, table=3, bool=1)
# - biz_127: FnB (118 Qs, 5 relational CSVs, table=2)
DEFAULT_VAL_BUSINESSES = ["biz_106", "biz_114", "biz_118", "biz_122", "biz_123", "biz_127"]


def build_splits(data_root: Path, out_dir: Path, smoke_size: int = 60) -> Dict[str, object]:
    sp = get_split_paths(data_root, "train")
    qs = [json.loads(l) for l in sp["questions"].read_text(encoding="utf-8").splitlines() if l.strip()]
    ans_list = [json.loads(l) for l in sp["answers"].read_text(encoding="utf-8").splitlines() if l.strip()]
    ans_map = {a["id"]: a for a in ans_list}

    all_biz = sorted({q["business_id"] for q in qs})
    val_biz = [b for b in DEFAULT_VAL_BUSINESSES if b in all_biz]
    train_biz = [b for b in all_biz if b not in set(val_biz)]

    train_qs = [q for q in qs if q["business_id"] in set(train_biz)]
    val_qs = [q for q in qs if q["business_id"] in set(val_biz)]

    # Build balanced stratified val_smoke (60 Qs):
    # - Guarantees equal representation across all 6 validation businesses (10 Qs/business)
    # - Covers all 8 answer types first via round-robin across businesses
    per_biz_cap = max(1, smoke_size // max(1, len(val_biz)))
    by_type_biz: Dict[str, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))
    for q in sorted(val_qs, key=lambda x: x["id"]):
        by_type_biz[ans_map[q["id"]]["type"]][q["business_id"]].append(q)

    smoke_selected: List[Dict] = []
    seen_ids = set()
    biz_counts: Counter[str] = Counter()

    # Step 1: guarantee representation for rare types first, sampling round-robin across businesses
    for t in ("table", "boolean", "unanswerable", "date", "string", "list", "percent", "number"):
        target_for_type = 4 if t in {"table", "boolean"} else 6
        picked_for_type = 0
        while picked_for_type < target_for_type and len(smoke_selected) < smoke_size:
            progressed = False
            for b in val_biz:
                if picked_for_type >= target_for_type or len(smoke_selected) >= smoke_size:
                    break
                if biz_counts[b] >= per_biz_cap:
                    continue
                bucket = by_type_biz[t][b]
                while bucket and bucket[0]["id"] in seen_ids:
                    bucket.pop(0)
                if bucket:
                    q = bucket.pop(0)
                    smoke_selected.append(q)
                    seen_ids.add(q["id"])
                    biz_counts[b] += 1
                    picked_for_type += 1
                    progressed = True
            if not progressed:
                break

    # Step 2: top up evenly across val_biz (respecting per_biz_cap first, then overflow if needed)
    biz_buckets: Dict[str, List[Dict]] = defaultdict(list)
    for q in sorted(val_qs, key=lambda x: x["id"]):
        if q["id"] not in seen_ids:
            biz_buckets[q["business_id"]].append(q)

    while len(smoke_selected) < smoke_size:
        added_any = False
        for b in val_biz:
            if len(smoke_selected) >= smoke_size:
                break
            if biz_counts[b] < per_biz_cap and biz_buckets[b]:
                q = biz_buckets[b].pop(0)
                smoke_selected.append(q)
                seen_ids.add(q["id"])
                biz_counts[b] += 1
                added_any = True
        if not added_any:
            # Allow overflow only if smoke_size is not a multiple of len(val_biz)
            for b in val_biz:
                if len(smoke_selected) >= smoke_size:
                    break
                if biz_buckets[b]:
                    q = biz_buckets[b].pop(0)
                    smoke_selected.append(q)
                    seen_ids.add(q["id"])
                    biz_counts[b] += 1
                    added_any = True
            if not added_any:
                break

    out_dir.mkdir(parents=True, exist_ok=True)

    def _write_jsonl(path: Path, items: List[Dict]) -> None:
        path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")

    _write_jsonl(out_dir / "train_questions.jsonl", train_qs)
    _write_jsonl(out_dir / "val_questions.jsonl", val_qs)
    _write_jsonl(out_dir / "val_smoke_questions.jsonl", smoke_selected)

    split_meta = {
        "train_businesses": train_biz,
        "val_businesses": val_biz,
        "counts": {
            "train_businesses": len(train_biz),
            "val_businesses": len(val_biz),
            "train_questions": len(train_qs),
            "val_questions": len(val_qs),
            "val_smoke_questions": len(smoke_selected),
        },
        "train_answer_types": dict(Counter(ans_map[q["id"]]["type"] for q in train_qs)),
        "val_answer_types": dict(Counter(ans_map[q["id"]]["type"] for q in val_qs)),
        "val_smoke_answer_types": dict(Counter(ans_map[q["id"]]["type"] for q in smoke_selected)),
        "val_smoke_by_business": dict(sorted(Counter(q["business_id"] for q in smoke_selected).items())),
        "val_smoke_ids": [q["id"] for q in smoke_selected],
    }
    (out_dir / "train_val_split.json").write_text(json.dumps(split_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return split_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Create train/val/val_smoke splits by business_id.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/splits"))
    parser.add_argument("--smoke-size", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config()
    data_root = args.data_root or resolve_data_root(cfg)
    meta = build_splits(data_root, args.out_dir, smoke_size=args.smoke_size)
    print(json.dumps({k: v for k, v in meta.items() if k != "val_smoke_ids"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
