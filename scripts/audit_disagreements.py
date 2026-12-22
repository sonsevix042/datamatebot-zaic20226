"""Unsupervised Disagreement Audit: group multi-attempt disagreements & failures by business."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from datamate.benchmark.metrics import canonicalize_for_voting


def build_disagreement_report(
    attempts_path: Path,
    questions_path: Path | None = None,
    min_attempts: int = 2,
) -> tuple[str, Dict[str, Any]]:
    by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for line in attempts_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        by_q[str(obj["question_id"])].append(obj)

    q_meta: Dict[str, Dict[str, Any]] = {}
    if questions_path and questions_path.is_file():
        for line in questions_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                q = json.loads(line)
                q_meta[str(q["id"])] = q

    flagged_by_biz: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    stats = {"total_questions": len(by_q), "disagreed": 0, "all_failed_or_abstain": 0}

    for qid, atts in sorted(by_q.items()):
        atts_sorted = sorted(atts, key=lambda x: int(x.get("attempt_idx", 0)))
        if len(atts_sorted) < min_attempts:
            continue
        canon_counts: Counter[str] = Counter()
        for a in atts_sorted:
            key = canonicalize_for_voting(a.get("record") or {})
            if key is not None:
                canon_counts[key] += 1

        is_disagreement = len(canon_counts) >= 2
        is_all_abstain = len(canon_counts) == 0
        if not is_disagreement and not is_all_abstain:
            continue

        if is_disagreement:
            stats["disagreed"] += 1
        if is_all_abstain:
            stats["all_failed_or_abstain"] += 1

        bid = str(atts_sorted[0].get("business_id") or q_meta.get(qid, {}).get("business_id") or "unknown")
        flagged_by_biz[bid].append(
            {
                "qid": qid,
                "question": q_meta.get(qid, {}).get("question", ""),
                "as_of_date": q_meta.get(qid, {}).get("as_of_date", ""),
                "reason_flag": "disagreement" if is_disagreement else "all_abstain_or_error",
                "distinct_answers": len(canon_counts),
                "attempts": atts_sorted,
            }
        )

    lines: List[str] = [
        "# Unsupervised Disagreement & Failure Audit",
        "",
        f"- Tổng câu hỏi có log: **{stats['total_questions']}**",
        f"- Số câu bất đồng (>= 2 đáp án khác nhau): **{stats['disagreed']}**",
        f"- Số câu toàn bộ attempt lỗi / abstain: **{stats['all_failed_or_abstain']}**",
        "",
    ]
    for bid in sorted(flagged_by_biz):
        items = flagged_by_biz[bid]
        lines.append(f"## Business `{bid}` ({len(items)} câu cần rà soát)")
        for item in items:
            lines.append(
                f"### `{item['qid']}` [{item['reason_flag']}] (distinct={item['distinct_answers']}, as_of={item['as_of_date']})"
            )
            if item["question"]:
                lines.append(f"> {item['question']}")
            for a in item["attempts"]:
                rec = a.get("record")
                err = a.get("error") or ""
                lines.append(
                    f"- **v{a.get('attempt_idx')} (`{a.get('engine')}`)** -> `{json.dumps(rec, ensure_ascii=False)}` "
                    f"(turns={a.get('turns')}, err={err!r})"
                )
                trace = a.get("trace") or []
                py_steps = [t for t in trace if t.get("tool") == "python"]
                if py_steps:
                    last_py = py_steps[-1]
                    code_snip = str(last_py.get("code", "")).strip().splitlines()[:6]
                    lines.append("  ```python")
                    lines.extend(f"  {ln}" for ln in code_snip)
                    lines.append("  ```")
                    if last_py.get("error"):
                        lines.append(f"  - stderr: `{last_py['error'][:250]}`")
            lines.append("")

    return "\n".join(lines).strip() + "\n", stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Unsupervised Disagreement Audit from attempts.jsonl.")
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--questions", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-attempts", type=int, default=2)
    args = parser.parse_args()

    out_path = args.out or (args.attempts.parent / "disagreement_audit.md")
    md_text, stats = build_disagreement_report(
        attempts_path=args.attempts,
        questions_path=args.questions,
        min_attempts=args.min_attempts,
    )
    out_path.write_text(md_text, encoding="utf-8")
    print(f"Written audit to {out_path}: {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
