"""Strict Rulebook §9 format validator, evaluator (+1 / 0 / -1), and voting canonicalizer."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from ..core.vn_utils import normalize_for_match, round_half_up

VALID_TYPES = {
    "number",
    "percent",
    "date",
    "boolean",
    "string",
    "list",
    "table",
    "unanswerable",
    "abstain",
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}(?:-\d{2})?$")


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_prediction_record(rec: Any) -> Tuple[bool, str]:
    """Validate a single prediction record against Rulebook §9 schema rules."""
    if not isinstance(rec, dict):
        return False, "record_not_dict"
    rtype = rec.get("type")
    if rtype not in VALID_TYPES:
        return False, f"invalid_type:{rtype}"

    if rtype == "abstain":
        return True, "ok"

    if rtype == "unanswerable":
        if "reason" in rec and rec["reason"] is not None and not isinstance(rec["reason"], str):
            return False, "invalid_reason_type"
        return True, "ok"

    if "answer" not in rec:
        return False, "missing_answer"
    ans = rec["answer"]

    if rtype in {"number", "percent"}:
        if not _is_real_number(ans):
            return False, f"{rtype}_not_json_number"
        return True, "ok"

    if rtype == "boolean":
        if not isinstance(ans, bool):
            return False, "boolean_not_bool"
        return True, "ok"

    if rtype == "date":
        if not isinstance(ans, str) or not _DATE_RE.match(ans):
            return False, "date_bad_format"
        return True, "ok"

    if rtype == "string":
        if not isinstance(ans, str):
            return False, "string_not_str"
        return True, "ok"

    if rtype == "list":
        if not isinstance(ans, list):
            return False, "list_not_array"
        for item in ans:
            if isinstance(item, (dict, list)) or item is None:
                return False, "list_invalid_element"
        return True, "ok"

    if rtype == "table":
        if not isinstance(ans, dict):
            return False, "table_not_object"
        cols = ans.get("columns")
        rows = ans.get("rows")
        if not isinstance(cols, list) or not cols or not all(isinstance(c, str) for c in cols):
            return False, "table_invalid_columns"
        if not isinstance(rows, list):
            return False, "table_invalid_rows"
        ncols = len(cols)
        for row in rows:
            if not isinstance(row, list) or len(row) != ncols:
                return False, "table_row_length_mismatch"
            for cell in row:
                if cell is None or isinstance(cell, (dict, list)):
                    return False, "table_invalid_cell"
        return True, "ok"

    return False, "unknown"


def _match_scalar_or_text(pred_val: Any, gold_val: Any, aliases: Optional[List[Any]] = None) -> bool:
    if _is_real_number(gold_val):
        return _is_real_number(pred_val) and abs(float(pred_val) - float(gold_val)) <= 1e-6
    if isinstance(gold_val, bool):
        return isinstance(pred_val, bool) and pred_val == gold_val
    if isinstance(gold_val, str):
        if not isinstance(pred_val, str):
            return False
        accepted = {normalize_for_match(gold_val)}
        if aliases:
            for a in aliases:
                accepted.add(normalize_for_match(a))
        return normalize_for_match(pred_val) in accepted
    return pred_val == gold_val


def _match_table(pred_tbl: Dict[str, Any], gold_tbl: Dict[str, Any], gold_aliases: List[Any]) -> bool:
    p_cols = pred_tbl["columns"]
    g_cols = gold_tbl["columns"]
    p_rows = pred_tbl["rows"]
    g_rows = gold_tbl["rows"]

    if len(p_cols) != len(g_cols) or len(p_rows) != len(g_rows):
        return False
    if not g_rows:
        return True

    # Rulebook §9: match columns by normalized name if all match, else by position
    norm_p = [normalize_for_match(c) for c in p_cols]
    norm_g = [normalize_for_match(c) for c in g_cols]
    if len(set(norm_p)) == len(norm_p) and set(norm_p) == set(norm_g):
        col_order = [norm_p.index(ng) for ng in norm_g]
    else:
        col_order = list(range(len(g_cols)))

    reordered_p_rows = [[row[idx] for idx in col_order] for row in p_rows]
    used = [False] * len(reordered_p_rows)

    for g_idx, g_row in enumerate(g_rows):
        row_aliases = gold_aliases[g_idx] if g_idx < len(gold_aliases) and isinstance(gold_aliases[g_idx], list) else []
        matched = False
        for p_idx, p_row in enumerate(reordered_p_rows):
            if used[p_idx]:
                continue
            row_ok = True
            for c_idx, (pv, gv) in enumerate(zip(p_row, g_row)):
                cell_aliases = row_aliases if c_idx == 0 else None
                if not _match_scalar_or_text(pv, gv, cell_aliases):
                    row_ok = False
                    break
            if row_ok:
                used[p_idx] = True
                matched = True
                break
        if not matched:
            return False
    return True


def score_single(pred: Optional[Dict[str, Any]], gold: Dict[str, Any]) -> Tuple[int, str]:
    """Score one prediction against gold according to Rulebook §7 & §9 (+1 / 0 / -1)."""
    if pred is None or pred.get("type") == "abstain":
        return 0, "abstain"

    # Rulebook §7: unanswerable with non-string reason is treated as blank/abstain (0)
    if pred.get("type") == "unanswerable" and "reason" in pred and pred["reason"] is not None and not isinstance(pred["reason"], str):
        return 0, "invalid_reason_abstain"

    ok, reason = validate_prediction_record(pred)
    if not ok:
        return -1, f"format_error:{reason}"

    ptype = pred["type"]
    gtype = gold["type"]
    if ptype != gtype:
        return -1, "type_mismatch"

    if ptype == "unanswerable":
        return 1, "correct"

    pans = pred["answer"]
    gans = gold["answer"]
    aliases = gold.get("alias") or []

    if ptype == "number":
        if abs(float(pans) - float(gans)) <= 1e-6:
            return 1, "correct"
        return -1, "wrong_value"

    if ptype == "percent":
        if abs(float(pans) - float(gans)) <= 1e-6:
            return 1, "correct"
        return -1, "wrong_value"

    if ptype == "boolean":
        return (1, "correct") if pans == gans else (-1, "wrong_value")

    if ptype == "date":
        return (1, "correct") if pans == gans else (-1, "wrong_value")

    if ptype == "string":
        return (1, "correct") if _match_scalar_or_text(pans, gans, aliases) else (-1, "wrong_value")

    if ptype == "list":
        if len(pans) != len(gans):
            return -1, "list_length_mismatch"
        for idx, (pv, gv) in enumerate(zip(pans, gans)):
            item_aliases = aliases[idx] if idx < len(aliases) and isinstance(aliases[idx], list) else None
            if not _match_scalar_or_text(pv, gv, item_aliases):
                return -1, "wrong_value"
        return 1, "correct"

    if ptype == "table":
        return (1, "correct") if _match_table(pans, gans, aliases) else (-1, "wrong_value")

    return -1, "unknown"


def evaluate_predictions(
    preds_by_id: Dict[str, Dict[str, Any]],
    golds: List[Dict[str, Any]],
    questions_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute official DataMate score (+1 / 0 / -1) and detailed breakdowns."""
    total = len(golds)
    total_score = 0
    counts = {"correct": 0, "abstain": 0, "wrong": 0}
    by_type: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "abstain": 0, "wrong": 0, "score": 0})
    by_biz: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "abstain": 0, "wrong": 0, "score": 0})
    error_reasons: Dict[str, int] = defaultdict(int)

    for gold in golds:
        qid = gold["id"]
        pred = preds_by_id.get(qid)
        sc, detail = score_single(pred, gold)
        total_score += sc

        gtype = gold["type"]
        by_type[gtype]["n"] += 1
        by_type[gtype]["score"] += sc

        biz = questions_by_id[qid]["business_id"] if questions_by_id and qid in questions_by_id else "unknown"
        by_biz[biz]["n"] += 1
        by_biz[biz]["score"] += sc

        if sc == 1:
            counts["correct"] += 1
            by_type[gtype]["correct"] += 1
            by_biz[biz]["correct"] += 1
        elif sc == 0:
            counts["abstain"] += 1
            by_type[gtype]["abstain"] += 1
            by_biz[biz]["abstain"] += 1
        else:
            counts["wrong"] += 1
            by_type[gtype]["wrong"] += 1
            by_biz[biz]["wrong"] += 1
            error_reasons[detail] += 1

    return {
        "total": total,
        "total_score": total_score,
        "normalized_score": round(total_score / total, 4) if total else 0.0,
        "accuracy": round(counts["correct"] / total, 4) if total else 0.0,
        "abstain_rate": round(counts["abstain"] / total, 4) if total else 0.0,
        "wrong_rate": round(counts["wrong"] / total, 4) if total else 0.0,
        "counts": counts,
        "error_reasons": dict(error_reasons),
        "by_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "by_business": {k: dict(v) for k, v in sorted(by_biz.items())},
    }


def _canon_scalar(v: Any) -> Any:
    if _is_real_number(v):
        fv = float(v)
        if abs(fv - round(fv)) <= 1e-6:
            return int(round(fv))
        return round(fv, 6)
    if isinstance(v, str):
        return normalize_for_match(v)
    return v


def canonicalize_for_voting(rec: Dict[str, Any]) -> Optional[str]:
    """Produce a stable canonical key for valid predictions so equivalent answers share votes."""
    ok, _ = validate_prediction_record(rec)
    if not ok or rec.get("type") == "abstain":
        return None
    rtype = rec["type"]
    if rtype == "unanswerable":
        return json.dumps({"type": "unanswerable"}, ensure_ascii=False)

    ans = rec["answer"]
    if rtype == "number":
        canon: Any = _canon_scalar(ans)
    elif rtype == "percent":
        canon = round_half_up(float(ans), 2)
    elif rtype in {"boolean", "date"}:
        canon = ans
    elif rtype == "string":
        canon = normalize_for_match(ans)
    elif rtype == "list":
        canon = [_canon_scalar(x) for x in ans]
    elif rtype == "table":
        cols = [normalize_for_match(c) for c in ans["columns"]]
        rows = [[_canon_scalar(c) for c in r] for r in ans["rows"]]
        rows_sorted = sorted(rows, key=lambda r: json.dumps(r, ensure_ascii=False))
        canon = {"columns": cols, "rows": rows_sorted}
    else:
        canon = ans

    return json.dumps({"type": rtype, "answer": canon}, ensure_ascii=False, sort_keys=True)
