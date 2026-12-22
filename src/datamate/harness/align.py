"""Up-front behavioral status-label alignment against rulebook.md (cached per shop)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
import pandas as pd

from ..core.hygiene import is_pii_column_name, normalize_col_name
from .llm_client import ChatClient
from .preprocess import (
    _detect_order_key_col,
    _has_status_values,
    _is_id_or_code_column,
    _is_order_status,
    _is_status_note,
)

_STATUS_COL_HINTS = (
    "pttt",
    "httt",
    "loaitt",
    "hinhthuc",
    "thanhtoan",
    "phuongthuc",
    "loaidon",
    "kenh",
    "ketqua",
)
_SKIP_TEXT_COL_HINTS = ("donvi", "dvt", "unit", "sanpham", "tenhang", "mathang", "noidung", "ghichu", "note", "nhom", "danhmuc", "loaihang", "thuonghieu", "laixe", "nhacungcap", "nhanvien", "tracuu")
_AMOUNT_HINTS = ("thanhtien", "tongtien", "doanhthu", "tien", "amount", "total", "giatri")
_DATE_HINTS = ("ngay", "date", "thoigian")


def _extract_status_rulebook_snippet(rulebook_text: str) -> str:
    """Keep Rulebook §1, §4, §8 lines relevant to order status & payment labels."""
    keep_sections = {"1", "4", "8"}
    lines = rulebook_text.splitlines()
    out: List[str] = []
    cur_sec: Optional[str] = None
    for line in lines:
        m = re.match(r"^##\s+(\d+)\.", line)
        if m:
            cur_sec = m.group(1)
        if cur_sec in keep_sections:
            out.append(line)
    return "\n".join(out).strip() or rulebook_text[:4000]


def _pick_helper_columns(df: pd.DataFrame, pq_path: Path) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    data_cols = [c for c in df.columns if not str(c).startswith("__") and not str(c).endswith(("__raw", "__filled", "__number", "__unit", "__base", "__addons", "__items", "__datetime"))]
    order_key = _detect_order_key_col(df, data_cols)
    if order_key and f"{order_key}__filled" in df.columns:
        order_key = f"{order_key}__filled"

    amount_col: Optional[str] = None
    for c in data_cols:
        norm = normalize_col_name(c)
        if norm == "tt" or any(h in norm for h in _AMOUNT_HINTS):
            cand = f"{c}__number" if f"{c}__number" in df.columns else c
            if pd.api.types.is_numeric_dtype(df[cand]):
                amount_col = cand
                break

    date_col: Optional[str] = None
    for c in data_cols:
        norm = normalize_col_name(c)
        if any(h in norm for h in _DATE_HINTS) and f"{c}__raw" in df.columns:
            date_col = f"{c}__filled" if f"{c}__filled" in df else c
            break

    return order_key, amount_col, date_col


def compute_behavioral_fingerprints(parquet_dir: Path) -> List[Dict[str, Any]]:
    """Compute DuckDB behavioral fingerprints for candidate status/payment columns."""
    parquet_dir = Path(parquet_dir)
    pq_files = sorted(p for p in parquet_dir.glob("*.parquet") if not p.stem.endswith("__excluded"))
    if not pq_files:
        return []

    con = duckdb.connect(":memory:")
    con.execute("SET threads=2")
    con.execute("SET memory_limit='2GB'")
    table_dfs: Dict[str, pd.DataFrame] = {}
    table_meta: Dict[str, Tuple[Optional[str], Optional[str], Optional[str]]] = {}
    other_order_keys: Dict[str, set[str]] = {}

    try:
        for pq in pq_files:
            tname = pq.stem
            df = pd.read_parquet(pq)
            if df.empty:
                continue
            if "__repeat_of_earlier_row" in df:
                df = df.loc[~df["__repeat_of_earlier_row"]]
            table_dfs[tname] = df
            okey, acol, dcol = _pick_helper_columns(df, pq)
            table_meta[tname] = (okey, acol, dcol)
            con.register(tname, df)
            if okey and okey in df.columns:
                other_order_keys[tname] = {str(x).strip() for x in df[okey].dropna().tolist() if str(x).strip()}

        candidates: List[Dict[str, Any]] = []
        for tname, df in table_dfs.items():
            okey, acol, dcol = table_meta[tname]
            other_union: set[str] = set()
            for ot, keys in other_order_keys.items():
                if ot != tname:
                    other_union.update(keys)

            for col in df.columns:
                scol = str(col)
                if scol.startswith("__") or scol.endswith(("__raw", "__filled", "__number", "__unit", "__base", "__addons", "__items", "__datetime")):
                    continue
                if is_pii_column_name(scol) or _is_id_or_code_column(scol) or f"{scol}__number" in df:
                    continue
                if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                    continue
                norm = normalize_col_name(scol)
                if any(h in norm for h in _DATE_HINTS):
                    continue
                # A sparse note can hold the only cancellation/return label.
                is_note = _is_status_note(scol, df[col])
                if not is_note and any(h in norm for h in _SKIP_TEXT_COL_HINTS):
                    continue
                if norm == "tt" or (not okey and norm in {"xuly", "tinhtrang"}):
                    # TT can be a total. Xử lý / Tình trạng can describe
                    # repairs and product condition in a non-order ledger.
                    if not _has_status_values(df[col]):
                        continue
                if f"{scol}__filled" in df:
                    scol = f"{scol}__filled"
                values = df[scol].dropna().astype(str).str.strip()
                values = values[values.ne("")]
                n_labels = values.nunique()
                is_status = is_note or norm == "tt" or _is_order_status(norm)
                is_priority = is_status or any(h in norm for h in _STATUS_COL_HINTS)
                if n_labels > (15 if is_priority else 8) or not n_labels:
                    continue
                if not is_note and (len(values) < 3 or n_labels < 2):
                    continue

                q_col = scol.replace('"', '""')
                order_expr = f'COUNT(DISTINCT "{okey.replace(chr(34), chr(34)*2)}")' if okey else "COUNT(*)"
                neg_expr = (
                    f'AVG(CASE WHEN TRY_CAST("{acol.replace(chr(34), chr(34)*2)}" AS DOUBLE) < 0 THEN 1.0 ELSE 0.0 END)'
                    if acol
                    else "0.0"
                )
                min_d_expr = f'MIN("{dcol.replace(chr(34), chr(34)*2)}")' if dcol else "NULL"
                max_d_expr = f'MAX("{dcol.replace(chr(34), chr(34)*2)}")' if dcol else "NULL"

                sql = (
                    f'SELECT TRIM(CAST("{q_col}" AS VARCHAR)) AS val, '
                    f'COUNT(*) AS line_count, {order_expr} AS order_count, '
                    f'ROUND({neg_expr}, 4) AS neg_ratio, {min_d_expr} AS min_date, {max_d_expr} AS max_date '
                    f'FROM "{tname}" WHERE "{q_col}" IS NOT NULL AND TRIM(CAST("{q_col}" AS VARCHAR)) <> \'\' '
                    f'GROUP BY 1 ORDER BY line_count DESC'
                )
                rows = con.execute(sql).fetchall()

                value_fps: List[Dict[str, Any]] = []
                for val, lcnt, ocnt, nratio, mind, maxd in rows:
                    overlap_pct = 0.0
                    if okey and other_union:
                        sub_keys = {
                            str(x).strip()
                            for x in df.loc[values.index[values.eq(str(val))], okey].dropna().tolist()
                            if str(x).strip()
                        }
                        if sub_keys:
                            overlap_pct = round(100.0 * len(sub_keys & other_union) / len(sub_keys), 1)
                    value_fps.append(
                        {
                            "value": str(val),
                            "line_count": int(lcnt),
                            "order_count": int(ocnt),
                            "neg_amount_ratio": float(nratio or 0.0),
                            "date_span": f"{mind}..{maxd}" if mind or maxd else "",
                            "cross_table_overlap_pct": overlap_pct,
                        }
                    )

                candidates.append(
                    {
                        "table": tname,
                        "column": scol,
                        "priority": is_priority,
                        "order_status": is_status,
                        "values": value_fps,
                    }
                )
        # Put explicit status/payment columns first and keep at most 6 columns
        candidates.sort(key=lambda x: (not x["order_status"], not x["priority"], len(x["values"])))
        return candidates[:6]
    finally:
        con.close()


def _parse_json_mapping(text: str) -> Optional[Dict[str, Dict[str, str]]]:
    """Parse `{"table.column": {"raw_val": "canonical_meaning"}}` from LLM response."""
    raw = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
    if m:
        raw = m.group(1)
    else:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end > start:
            raw = raw[start : end + 1]
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return None
        clean: Dict[str, Dict[str, str]] = {}
        for k, v in obj.items():
            if isinstance(v, dict):
                clean[str(k)] = {str(vk): str(vv).strip() for vk, vv in v.items()}
        return clean if clean else None
    except Exception:
        return None


def align_business_labels(
    client: ChatClient,
    parquet_dir: Path,
    rulebook_text: str,
    readings: int = 5,
    early_stop: int = 3,
    force: bool = False,
    biz_dir: Optional[Path] = None,
) -> Path:
    """Align status/payment column values against Rulebook and write `aligned_catalog.md`."""
    parquet_dir = Path(parquet_dir)
    catalog_path = parquet_dir / "catalog.md"
    aligned_path = parquet_dir / "aligned_catalog.md"
    base_catalog = catalog_path.read_text(encoding="utf-8") if catalog_path.is_file() else ""
    if aligned_path.is_file() and not force and base_catalog.strip():
        cached = aligned_path.read_text(encoding="utf-8")
        if cached.startswith(base_catalog.rstrip() + "\n\n## Đối chiếu nhãn trạng thái"):
            return aligned_path

    candidates = compute_behavioral_fingerprints(parquet_dir)
    if not candidates:
        aligned_path.write_text(base_catalog, encoding="utf-8")
        return aligned_path

    rule_snippet = _extract_status_rulebook_snippet(rulebook_text)
    fp_json = json.dumps(
        [{"key": f"{c['table']}.{c['column']}", "values": c["values"]} for c in candidates],
        ensure_ascii=False,
        indent=2,
    )

    prompt = (
        "Hãy đối chiếu các giá trị thực tế của cột trạng thái / hình thức dưới đây với quy tắc của Rulebook.\n"
        "Với mỗi `table.column`, hãy gán từng giá trị về đúng nhóm nghĩa chuẩn trong Rulebook:\n"
        "- Với trạng thái đơn hàng: `hoàn thành`, `huỷ`, `trả hàng`, `đang giao`, hoặc `khác (<mô tả>)`.\n"
        "- Với hình thức thanh toán: `tiền mặt`, `chuyển khoản`, `COD`, `ghi nợ`, `sàn TMĐT`, hoặc `khác (<mô tả>)`.\n"
        "- Với loại cột khác: gán nhãn ngắn gọn theo ý nghĩa dữ liệu.\n\n"
        "Trả về DUY NHẤT một JSON object dạng:\n"
        '```json\n{"ten_bang.ten_cot": {"gia_tri_goc": "nhom_chuan"}}\n```\n\n'
        f"## Trích đoạn Rulebook\n{rule_snippet}\n\n"
        f"## Behavioral Fingerprints của dữ liệu\n{fp_json}\n"
    )

    parsed_readings: List[Dict[str, Dict[str, str]]] = []
    for r in range(max(1, readings)):
        resp = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": "Bạn là chuyên gia đối chiếu dữ liệu kế toán Việt Nam với Rulebook. Chỉ trả về JSON mapping hợp lệ.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            seed=100 + r,
            max_tokens=2048,
            enable_thinking=True,
            biz_dir=biz_dir,
        )
        mapping = _parse_json_mapping(resp.content)
        if mapping is not None:
            parsed_readings.append(mapping)
            if len(parsed_readings) >= early_stop:
                recent = [json.dumps(x, sort_keys=True, ensure_ascii=False) for x in parsed_readings[:early_stop]]
                if len(set(recent)) == 1:
                    break

    if not parsed_readings:
        aligned_path.write_text(base_catalog, encoding="utf-8")
        return aligned_path

    # Aggregate majority votes & detect AMBIGUOUS splits
    votes: Dict[str, Dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    for rd in parsed_readings:
        for key, kv in rd.items():
            for raw_val, label in kv.items():
                votes[key][raw_val][label] += 1

    lines: List[str] = [
        base_catalog.rstrip(),
        "",
        "## Đối chiếu nhãn trạng thái với Rulebook (Behavioral Alignment)",
        f"- Số lượt đọc đồng thuận: **{len(parsed_readings)}** lượt.",
        "- **Nhắc nhanh Rulebook:** Doanh thu (§1) tính các đơn `hoàn thành` và `đang giao` (chỉ bỏ `huỷ` và `trả hàng`). Công nợ (§4) bỏ `huỷ`, bỏ `COD` và `sàn TMĐT` (đơn `trả hàng` vẫn tính nếu còn nợ).",
    ]
    for c in candidates:
        key = f"{c['table']}.{c['column']}"
        lines.append(f"- Cột `{key}`:")
        for vfp in c["values"]:
            raw_val = vfp["value"]
            cnt = votes.get(key, {}).get(raw_val)
            if not cnt:
                lines.append(
                    f"  - `{raw_val}` (lines={vfp['line_count']}, orders={vfp['order_count']}, neg={vfp['neg_amount_ratio']}, overlap={vfp['cross_table_overlap_pct']}%): *(chưa ánh xạ)*"
                )
                continue
            top = cnt.most_common(2)
            leader, l_votes = top[0]
            if len(top) > 1 and top[1][1] >= 0.5 * l_votes:
                runner, r_votes = top[1]
                lines.append(
                    f"  - `{raw_val}` -> **AMBIGUOUS** (`{leader}` {l_votes} vs `{runner}` {r_votes}; lines={vfp['line_count']}, neg={vfp['neg_amount_ratio']}, overlap={vfp['cross_table_overlap_pct']}%) — hãy kiểm tra trực tiếp bằng code!"
                )
            else:
                lines.append(
                    f"  - `{raw_val}` -> **{leader}** ({l_votes}/{len(parsed_readings)} phiếu; lines={vfp['line_count']}, orders={vfp['order_count']}, overlap={vfp['cross_table_overlap_pct']}%)"
                )

    aligned_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return aligned_path
