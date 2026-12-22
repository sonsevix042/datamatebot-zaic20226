"""Validate submission.jsonl against Rulebook §9 format rules and optionally score against answers.jsonl."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict

from datamate.benchmark.metrics import evaluate_predictions, validate_prediction_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate DataMate submission.jsonl format and score if gold is given.")
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--answers", type=Path, default=None)
    args = parser.parse_args()

    qs = [json.loads(l) for l in args.questions.read_text(encoding="utf-8").splitlines() if l.strip()]
    q_by_id = {q["id"]: q for q in qs}

    preds: Dict[str, Dict] = {}
    errors = []
    type_counts: Counter[str] = Counter()

    for line_no, raw in enumerate(args.submission.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc})")
            continue
        qid = rec.get("id")
        if not isinstance(qid, str) or qid not in q_by_id:
            errors.append(f"Line {line_no}: unknown id={qid!r}")
            continue
        if qid in preds:
            errors.append(f"Line {line_no}: duplicate id={qid}")
            continue
        ok, reason = validate_prediction_record(rec)
        if not ok:
            errors.append(f"Line {line_no} ({qid}): {reason}")
            continue
        preds[qid] = rec
        type_counts[rec["type"]] += 1

    missing = len(q_by_id) - len(preds)
    summary = {
        "questions_total": len(q_by_id),
        "valid_predictions": len(preds),
        "missing_as_abstain": missing,
        "format_errors_count": len(errors),
        "type_distribution": dict(type_counts),
        "sample_errors": errors[:10],
    }

    if args.answers is not None and args.answers.exists():
        golds = [json.loads(l) for l in args.answers.read_text(encoding="utf-8").splitlines() if l.strip()]
        golds = [g for g in golds if g["id"] in q_by_id]
        summary["evaluation"] = evaluate_predictions(preds, golds, q_by_id)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
