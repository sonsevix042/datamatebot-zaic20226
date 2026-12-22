"""Pure-Python Plotly chart spec builder and validator for Chatbot Mode."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_CHART_KEYWORDS = (
    "biểu đồ",
    "bieu do",
    "xu hướng",
    "xu huong",
    "theo tháng",
    "theo ngày",
    "phân bổ",
    "phan bo",
    "tỉ trọng",
    "ti trong",
    "so sánh",
    "so sanh",
    "top ",
    "xếp hạng",
    "chart",
    "trend",
)
_DATE_LABEL_RE = re.compile(r"^(?:\d{4}-\d{2}(?:-\d{2})?|t\d{1,2}(?:[-/]\d{4})?|tháng\s*\d{1,2})$", re.I)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _wants_chart(question: str) -> bool:
    low = (question or "").lower()
    return any(k in low for k in _CHART_KEYWORDS)


def extract_or_build_chart(
    question: str,
    record: Optional[Dict[str, Any]],
    sandbox_chart_spec: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Return a validated Plotly figure dict `{"data": [...], "layout": {...}}` when appropriate.

    Never requires `plotly` to be installed at generation time (Streamlit renders dict specs directly).
    """
    if isinstance(sandbox_chart_spec, dict) and isinstance(sandbox_chart_spec.get("data"), list) and sandbox_chart_spec["data"]:
        layout = sandbox_chart_spec.get("layout") if isinstance(sandbox_chart_spec.get("layout"), dict) else {}
        return {"data": sandbox_chart_spec["data"], "layout": layout}

    if not record or record.get("type") != "table":
        return None
    ans = record.get("answer")
    if not isinstance(ans, dict):
        return None
    cols: List[str] = ans.get("columns") or []
    rows: List[List[Any]] = ans.get("rows") or []
    if len(cols) < 2 or len(rows) < 2:
        return None

    # Find numeric value columns (index >= 1)
    num_col_indices = [
        ci for ci in range(1, len(cols)) if any(_is_num(r[ci]) for r in rows if ci < len(r))
    ]
    if not num_col_indices:
        return None

    # Build chart if user asked for chart/trend/comparison OR table is small and clear (<= 24 rows)
    if not _wants_chart(question) and len(rows) > 24:
        return None

    x_vals = [str(r[0]) for r in rows]
    is_time_series = all(_DATE_LABEL_RE.match(x.strip()) for x in x_vals)

    traces: List[Dict[str, Any]] = []
    for ci in num_col_indices[:4]:
        y_vals = [r[ci] if ci < len(r) and _is_num(r[ci]) else 0 for r in rows]
        if is_time_series:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines+markers",
                    "name": str(cols[ci]),
                    "x": x_vals,
                    "y": y_vals,
                }
            )
        else:
            traces.append(
                {
                    "type": "bar",
                    "name": str(cols[ci]),
                    "x": x_vals,
                    "y": y_vals,
                }
            )

    layout = {
        "title": {"text": question[:80]},
        "xaxis": {"title": str(cols[0])},
        "yaxis": {"title": str(cols[num_col_indices[0]]) if len(num_col_indices) == 1 else "Giá trị"},
        "barmode": "group" if (not is_time_series and len(traces) > 1) else None,
        "margin": {"l": 40, "r": 20, "t": 45, "b": 40},
    }
    layout = {k: v for k, v in layout.items() if v is not None}
    return {"data": traces, "layout": layout}
