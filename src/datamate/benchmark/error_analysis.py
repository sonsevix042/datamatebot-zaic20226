"""Structured error breakdown (dirty VN data vs schema/column mismatch vs logic/rule error) + Go/No-Go gate."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .metrics import evaluate_predictions, score_single

_EXC_LINE_RE = re.compile(
    r"(?:Error:|Exception:|TimeoutExpired|Missing result|Không tìm thấy|Schema validation|InvalidOperation)"
)

_DIRTY_VN_MARKERS = (
    "valueerror",
    "could not convert",
    "unicodedecodeerror",
    "invalid literal",
    "time data",
    "parse",
    "decimal",
    "format_error",
)
_SCHEMA_MARKERS = (
    "keyerror",
    "filenotfounderror",
    "no such table",
    "no such column",
    "indexerror",
    "attributeerror",
    "assertionerror",
    "missing_result",
    "no_code",
)


def classify_failure_bucket(score: int, detail: str, meta: Dict[str, Any]) -> str:
    """Map a non-+1 prediction into one of the 3 actionable buckets from v2 Step 2.4 (+ abstain/timeout)."""
    if score == 1:
        return "correct"

    err_type = str(meta.get("error_type", "")).lower()
    stderr = str(meta.get("stderr", "")).lower()
    combined = f"{detail.lower()} {err_type} {stderr}"

    if detail == "abstain" or err_type == "timeout":
        if err_type in {"runtime_error", "format_error", "missing_result", "no_code"}:
            pass
        else:
            return "abstain_or_timeout"

    if any(m in combined for m in _DIRTY_VN_MARKERS):
        return "dirty_vn_data"
    if any(m in combined for m in _SCHEMA_MARKERS) or err_type in {"runtime_error", "missing_result", "no_code"}:
        return "schema_or_column_mismatch"
    if err_type in {"ok", ""} and detail in {"wrong_value", "type_mismatch", "list_length_mismatch"}:
        return "logic_or_rule_error"
    return "abstain_or_timeout" if score == 0 else "logic_or_rule_error"


def analyze_errors(
    preds_by_id: Dict[str, Dict[str, Any]],
    golds: List[Dict[str, Any]],
    questions_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute official metrics + 3-bucket root-cause breakdown + Go/No-Go gate for Week 3."""
    eval_report = evaluate_predictions(preds_by_id, golds, questions_by_id)

    buckets: Counter[str] = Counter()
    bucket_by_type: Dict[str, Counter[str]] = defaultdict(Counter)
    top_stderr: Counter[str] = Counter()
    sample_failures: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    answerable_total = 0
    answerable_logic_errors = 0

    for gold in golds:
        qid = gold["id"]
        pred = preds_by_id.get(qid)
        sc, detail = score_single(pred, gold)
        meta = (pred or {}).get("_meta") or {}
        bucket = classify_failure_bucket(sc, detail, meta)
        buckets[bucket] += 1
        bucket_by_type[gold["type"]][bucket] += 1

        if gold["type"] != "unanswerable":
            answerable_total += 1
            if bucket == "logic_or_rule_error":
                answerable_logic_errors += 1

        if sc != 1:
            stderr_snip = [ln.strip() for ln in str(meta.get("stderr", "")).splitlines() if ln.strip()]
            if stderr_snip:
                chosen_line = None
                for ln in reversed(stderr_snip):
                    if _EXC_LINE_RE.search(ln):
                        chosen_line = ln
                        break
                if chosen_line is None:
                    for ln in reversed(stderr_snip):
                        if not set(ln) <= {"~", "^", " "}:
                            chosen_line = ln
                            break
                if chosen_line is None:
                    chosen_line = stderr_snip[-1]
                top_stderr[chosen_line[:140]] += 1
            if len(sample_failures[bucket]) < 5:
                sample_failures[bucket].append(
                    {
                        "id": qid,
                        "business_id": (questions_by_id or {}).get(qid, {}).get("business_id", meta.get("business_id", "")),
                        "gold_type": gold["type"],
                        "detail": detail,
                        "error_type": meta.get("error_type", ""),
                        "stderr": str(meta.get("stderr", ""))[:200],
                    }
                )

    logic_rate = round(answerable_logic_errors / answerable_total, 4) if answerable_total else 0.0
    if logic_rate > 0.15:
        go_no_go = {
            "decision": "GO_FULL_WEEK3_RFT_SFT",
            "reason": f"Lỗi logic/code trên câu trả lời được là {logic_rate * 100:.1f}% (> 15%) — nên chạy Tuần 3 Full (RFT + QLoRA SFT).",
        }
    else:
        go_no_go = {
            "decision": "COMPACT_WEEK3_OR_SKIP",
            "reason": f"Lỗi logic/code trên câu trả lời được chỉ {logic_rate * 100:.1f}% (<= 15%) — có thể chạy Tuần 3 rút gọn và dồn CU cho Chatbot/Demo.",
        }

    return {
        "evaluation": eval_report,
        "failure_buckets": dict(buckets),
        "failure_buckets_by_type": {k: dict(v) for k, v in sorted(bucket_by_type.items())},
        "answerable_total": answerable_total,
        "answerable_logic_errors": answerable_logic_errors,
        "logic_error_rate_on_answerable": logic_rate,
        "go_no_go_recommendation": go_no_go,
        "top_stderr_lines": top_stderr.most_common(10),
        "sample_failures": dict(sample_failures),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DataMate prediction errors and Go/No-Go gate.")
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    args = parser.parse_args()

    preds_list = [json.loads(l) for l in args.preds.read_text(encoding="utf-8").splitlines() if l.strip()]
    preds_by_id = {p["id"]: p for p in preds_list if "id" in p}
    qs = [json.loads(l) for l in args.questions.read_text(encoding="utf-8").splitlines() if l.strip()]
    q_by_id = {q["id"]: q for q in qs}
    golds = [json.loads(l) for l in args.answers.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["id"] in q_by_id]

    report = analyze_errors(preds_by_id, golds, q_by_id)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
