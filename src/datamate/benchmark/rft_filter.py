"""Rejection Sampling (RFT) trajectory filter: anti-False-Positive AST audit and token-budget guard."""

from __future__ import annotations

import ast
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..core.prompts import apply_chat_template_safe, extract_python_code
from .metrics import score_single

_DATA_ACCESS_NAMES = frozenset(
    {
        "CLEAN_FILES",
        "BIZ_DIR",
        "CALENDAR_PATH",
        "open_sqlite_ro",
        "sqlite3",
        "read_csv",
        "read_excel",
        "read_sql",
        "read_sql_query",
        "open",
        "load_workbook",
        "DictReader",
        "reader",
        "get_tet_range",
        "load_calendar",
    }
)
_DATA_ACCESS_ATTRS = frozenset(
    {
        "open",
        "read_csv",
        "read_excel",
        "read_sql",
        "read_sql_query",
        "connect",
        "load_workbook",
        "iterdir",
        "glob",
        "rglob",
        "execute",
    }
)


def _has_data_access(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _DATA_ACCESS_NAMES:
            return True
        if isinstance(node, ast.Attribute) and node.attr in _DATA_ACCESS_ATTRS:
            return True
    return False


def _is_constant_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(node.operand, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_constant_expr(el) for el in node.elts)
    return False


def _has_data_logic(tree: ast.AST) -> bool:
    """True when the AST contains conditionals, comparisons, loops, comprehensions, or data indexing."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp, ast.Compare, ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return True
        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id in {"CLEAN_FILES", "BIZ_DIR"}:
                continue
            return True
    return False


def _answer_assignment_nodes(tree: ast.AST) -> List[ast.AST]:
    assigned: List[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "ANSWER":
                    assigned.append(node.value)
    return assigned


def inspect_code_for_false_positive(code: str, gold: Dict[str, Any]) -> Tuple[bool, str]:
    """AST guard rejecting lucky hardcoded guesses, especially for boolean / unanswerable / small ints."""
    if not code or not code.strip():
        return False, "empty_code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    has_access = _has_data_access(tree)
    if not has_access:
        return False, "no_data_access"

    gtype = gold.get("type")
    gans = gold.get("answer")
    is_small_num = (
        gtype in {"number", "percent"}
        and isinstance(gans, (int, float))
        and not isinstance(gans, bool)
        and abs(float(gans)) <= 2.0
    )

    if gtype in {"boolean", "unanswerable"} or is_small_num:
        has_logic = _has_data_logic(tree)
        ans_nodes = _answer_assignment_nodes(tree)
        all_const_answer = bool(ans_nodes) and all(_is_constant_expr(n) for n in ans_nodes)
        if all_const_answer and not has_logic:
            return False, f"trivial_constant_for_{gtype}"

    return True, "ok"


def estimate_messages_tokens(messages: List[Dict[str, str]], tokenizer: Any = None) -> int:
    """Measure exact token count via tokenizer when provided, else conservative chars/3.2 estimate."""
    if tokenizer is not None:
        try:
            text = apply_chat_template_safe(
                tokenizer, messages, add_generation_prompt=False, enable_thinking=False
            )
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    total_chars = sum(len(str(m.get("content", ""))) + 16 for m in messages)
    return int(total_chars / 3.2) + 32


def filter_rft_trajectories(
    raw_records: Iterable[Dict[str, Any]],
    gold_map: Dict[str, Dict[str, Any]],
    max_per_question: int = 2,
    max_tokens: int = 6144,
    tokenizer: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter raw RFT trajectories into a clean, deduplicated SFT dataset with audit metrics."""
    dropped: Dict[str, int] = defaultdict(int)
    by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    total_input = 0

    for rec in raw_records:
        total_input += 1
        qid = rec.get("id")
        gold = gold_map.get(qid) if qid else None
        if gold is None:
            dropped["missing_gold"] += 1
            continue

        sc = rec.get("score")
        if sc is None:
            pred = rec.get("record")
            if pred is None:
                dropped["wrong_score"] += 1
                continue
            sc, _ = score_single(pred, gold)
        if sc != 1:
            dropped["wrong_score"] += 1
            continue

        code = rec.get("code")
        messages = rec.get("messages") or []
        if not code and messages:
            for m in reversed(messages):
                if m.get("role") == "assistant":
                    code = extract_python_code(m.get("content", ""))
                    break
        code = (code or "").strip()

        ok_ast, ast_reason = inspect_code_for_false_positive(code, gold)
        if not ok_ast:
            dropped["false_positive_ast"] += 1
            dropped[f"fp_detail:{ast_reason}"] += 1
            continue

        tok_est = (
            estimate_messages_tokens(messages, tokenizer=tokenizer)
            if messages
            else estimate_messages_tokens([{"role": "assistant", "content": code}], tokenizer=tokenizer)
        )
        if tok_est > max_tokens:
            dropped["over_token_budget"] += 1
            continue

        item = dict(rec)
        item["code"] = code
        item["_est_tokens"] = tok_est
        by_qid[qid].append(item)

    kept: List[Dict[str, Any]] = []
    by_biz_kept: Dict[str, int] = defaultdict(int)
    token_lengths: List[int] = []

    for qid in sorted(by_qid.keys()):
        cands = sorted(by_qid[qid], key=lambda x: (int(x.get("turns", 1)), x.get("_est_tokens", 0)))
        seen_codes = set()
        q_kept = 0
        for c in cands:
            norm_code = "\n".join(line.rstrip() for line in c["code"].splitlines() if line.strip())
            if norm_code in seen_codes:
                dropped["duplicate_code"] += 1
                continue
            seen_codes.add(norm_code)
            if q_kept >= max_per_question:
                dropped["over_cap_per_question"] += 1
                continue
            out_item = {k: v for k, v in c.items() if not k.startswith("_")}
            kept.append(out_item)
            q_kept += 1
            biz_id = str(c.get("business_id", "unknown"))
            by_biz_kept[biz_id] += 1
            token_lengths.append(int(c["_est_tokens"]))

    stats = {
        "total_input": total_input,
        "kept_samples": len(kept),
        "unique_questions_covered": len({k["id"] for k in kept}),
        "dropped": dict(dropped),
        "by_business_kept": dict(sorted(by_biz_kept.items())),
        "max_est_tokens": max(token_lengths) if token_lengths else 0,
        "avg_est_tokens": round(sum(token_lengths) / len(token_lengths), 1) if token_lengths else 0.0,
    }
    return kept, stats


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
