"""Lossless Parquet preprocessing & catalog.md generator (Fuho-style, 0-CU local).

Design invariants:
1. NEVER apply business-rulebook decisions or silently drop raw values.
2. Separate repeated headers, text footers, arithmetic subtotals/totals, and date
   shape outliers into `<table>__excluded.parquet` with `__exclude_reason`.
3. Add clean companion columns (`<col>__filled`, `<col>__raw`, `<col>__number`,
   `<col>__unit`, `<col>__base`, `<col>__addons`, `<col>__items`,
   `__continuation_line`, `__repeat_of_earlier_row`) alongside raw columns.
4. Enforce strict boolean normalization across concatenated sheets so Fuho's
   43-question `'FalseFalse...'` bug can never occur.
5. Isolate per-file / per-column failures so a single messy column never crashes
   the entire business preprocessing.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..core.hygiene import is_pii_column_name, list_business_files, normalize_col_name
from ..core.vn_utils import (
    normalize_for_match,
    normalize_vi_text,
    open_sqlite_ro,
    parse_qty_and_unit,
    parse_vn_date,
    parse_vn_datetime,
    parse_vn_number,
)

_SHEET_YEAR_RE = re.compile(r"(?:^|[^\d])(202[0-9])(?:$|[^\d])")
_SHEET_SHORT_YM_RE = re.compile(r"(?:t|thang|tháng)\s*\d{1,2}\s*[-_/.]\s*(2[0-9])(?:$|[^\d])", re.I)

_DATE_NAME_HINTS = ("ngay", "date", "thoigian", "hansudung", "hsd", "sinhnhat", "giolap", "taoluc", "ngayban", "ngaydat", "ngaygiao", "ngaytra", "ngaynhap")
_NON_DATE_COL_HINTS = ("gia", "tien", "amount", "price", "cost", "von", "chiphi", "doanhthu", "thanhtien", "tong", "soluong", "qty", "diem", "point", "thutu", "phi", "discount", "giam", "vat", "thue", "no", "conlai", "khachtra")
_ID_EXACT_HINTS = frozenset({"id", "stt", "sothutu", "code", "ma", "sohd", "sophieu", "sdt", "phone", "cccd", "cmnd", "imei", "stk"})
_ID_SUBSTR_HINTS = ("madon", "mahang", "masp", "makh", "manv", "mancc", "maphieu", "mahoadon", "orderid", "ordercode", "sodienthoai", "dienthoai", "sotaikhoan", "taikhoan", "bienso", "masothue")


def _is_id_or_code_column(col_name: str) -> bool:
    norm = normalize_col_name(col_name)
    if not norm:
        return False
    if norm in _ID_EXACT_HINTS or norm in _ORDER_KEY_HINTS or norm.startswith(("id", "sohd", "sophieu")):
        return True
    if any(h in norm for h in _ID_SUBSTR_HINTS):
        return True
    if norm.startswith("ma") and norm not in {"mathang", "mausac", "mau", "max"}:
        # Handle ma_* columns not listed in _ID_SUBSTR_HINTS (e.g. ma_lo, ma_loai)
        raw_low = str(col_name).strip().lower()
        if raw_low.startswith(("ma_", "ma ", "mã_", "mã ")):
            return True
    return False


_ITEM_NAME_HINTS = ("tenhang", "tensanpham", "tensp", "sanpham", "mathang", "tenmon", "mon", "noidung", "hanghoa", "dichvu", "item", "product")
# Match whole normalized names only. For example, "Mã đơn vị" is not "Mã đơn".
_ORDER_KEY_PRIMARY_HINTS = {
    "madon", "madonhang", "orderid", "ordercode", "orderno", "ordernumber",
    "sohd", "sohoadon", "mahoadon", "mahd", "donso", "sodon", "sodonhang",
    "mabill", "sobill", "billid", "billno", "invoiceid", "invoiceno", "receiptid",
    "machungtu", "sochungtu", "soct", "maphieu", "madonnhap", "maphieunhap",
    "maphieuthu", "maphieutra", "manhaphang", "sophieu",
}
_ORDER_KEY_SECONDARY_HINTS = {"magd", "magiaodich", "hd", "bill", "hoadon", "invoice", "receipt"}
_ORDER_KEY_HINTS = _ORDER_KEY_PRIMARY_HINTS | _ORDER_KEY_SECONDARY_HINTS
_ORDER_DATES = {"date", "ngay", "ngayban", "thoigian", "ngaydat", "ngaydathang", "ngaylap",
                "ngaymua", "ngayhd", "ngaygiaodich", "ngayxuat", "ngaythang", "orderdate"}
_ORDER_ATTRS = {
    "khach", "khachhang", "tenkhachhang", "tenkhach", "tenkh", "khachhangten", "makh",
    "makhach", "makhachhang", "customer", "customerid", "hotenkhach", "sdt", "phone",
    "kenh", "kenhban", "kenhdat", "nguon", "hinhthucthanhtoan", "phuongthuctt",
    "khachtra", "bot", "thumaycu", "tiengiamcadon", "giamgiahd", "phiship",
}
_STATUS_NAMES = {"tiendo", "ttdon", "ttdonhang", "xuly", "xulydon", "ttgiaohang"}
_NOTE_NAMES = {"ghichu", "ghichutt", "ghichudon", "ghichudonhang", "note", "notes", "ordernote"}
_STATUS_VALUE_RE = re.compile(
    r"\b(?:huỷ|hủy|huy|cancel(?:led|ed)?|return(?:ed)?|trả (?:lại|hàng|về)|mang trả|hoàn (?:trả|hàng|thành)|"
    r"tra (?:lai|hang)|hoan (?:tra|hang)|(?:dang|chua) giao|"
    r"đang (?:giao|ship|vận chuyển|xử lý)|chưa giao|xong|thành công|cod|nợ|giao thất bại)\b",
    re.I,
)


def _has_status_values(values: pd.Series) -> bool:
    labels = values.dropna().unique()
    return 0 < len(labels) <= 15 and any(
        _STATUS_VALUE_RE.search(str(v)) or str(v).strip().lower() in {"trả", "hoàn", "completed", "done", "pending", "shipping", "paid"}
        for v in labels
    )


def _is_status_note(col: str, values: pd.Series) -> bool:
    return normalize_col_name(col) in _NOTE_NAMES and _has_status_values(values)


def _is_order_status(norm: str) -> bool:
    return norm in _STATUS_NAMES or norm.startswith(("trangthai", "tinhtrang", "status", "state"))


_DELIVERY_BATCH_HINTS = ("langiao", "luotgiao", "dotgiao", "sodot", "phieugiao", "deliveryround", "deliverybatch")
_HEADER_TOTAL_HINTS = (
    "tongdon",
    "tongthanhtoan",
    "tongsaugiam",
    "tongtien",
    "tongphieu",
    "tongcong",
    "khachcantra",
    "tongphaithu",
)
_HEADER_TOTAL_EXCLUDE_HINTS = ("conno", "conphaithu", "khachdatra", "khachtra", "datra", "dathanhtoan", "tongtienhang")
_LINE_AMOUNT_HINTS = ("thanhtien", "amount", "trigia", "tienhang", "tongtien", "tong")
_LINE_AMOUNT_EXCLUDE_HINTS = ("dongia", "giaban", "giavon", "giamgia", "chietkhau", "tongdon", "tongthanhtoan", "tongphieu", "conno", "khachtra")
_DEBT_SNAPSHOT_HINTS = ("conno", "congno", "conphaithu", "khachdatra", "khachtra", "datra", "dathanhtoan")
_PAYMENT_LEDGER_TABLE_HINTS = ("thanhtoan", "soquy", "thuchi", "phieuthu", "payment", "ledger")
_TOTAL_KEYWORD_RE = re.compile(
    r"^(?:tổng(?:\s+cộng|\s+kết|\s+tiền|\s+số|\s+hợp)?|tong\s+cong|cộng(?:\s+tất\s+cả)?|thành\s+tiền\s+tổng|grand\s*total|sub\s*total|subtotal|total)\b",
    re.I,
)
_NOTE_FOOTER_RE = re.compile(r"^(?:ghi ch[uú]|notes?)\s*:", re.I)
_NON_ITEM_FEE_RE = re.compile(
    r"(?:phí\s*(?:giao|ship|vận\s*chuyển|phục\s*vụ|đóng\s*gói|nền|dịch\s*vụ)|tiền\s*ship|ship|voucher|dùng\s+\d+\s+điểm|mã\s*giảm|giảm\s*giá|chiết\s*khấu|khuyến\s*mãi|phụ\s*thu|vat|thuế)",
    re.I,
)
_CURRENCY_WORDS = frozenset({"k", "tr", "triệu", "trieu", "đ", "vnđ", "vnd", "d", "tỷ", "ty", "%"})
_ADDON_PAREN_RE = re.compile(r"^(.*?)\s*\(\s*\+\s*([^)]+)\s*\)\s*$")
_ADDON_PLUS_PRICE_RE = re.compile(r"^(.*?)\s*\+\s*([^+]+\(\s*[\d.,]+\s*(?:k|tr|đ|vnđ|vnd)?\s*\))\s*$", re.I)
_LEADING_ZERO_CODE_RE = re.compile(r"^0\d{3,}$")


@dataclass
class PreprocessReport:
    """Summary returned by `preprocess_business`."""

    business_id: str
    tables: List[Dict[str, Any]] = field(default_factory=list)
    excluded_tables: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    catalog_path: Path = Path("catalog.md")
    manifest_path: Path = Path("manifest.json")


def _slugify(name: str) -> str:
    s = unicodedata.normalize("NFD", str(name or "table"))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "D")
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", s).strip("_").lower()
    return s or "table"


def _is_blank(val: object) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if pd.isna(val):
        return True
    if isinstance(val, str) and val.strip() in {"", "nan", "NaN", "None", "none", "NaT", "null", "NULL"}:
        return True
    return False


def _cell_str(val: object) -> str:
    if _is_blank(val):
        return ""
    if isinstance(val, (dt.datetime, pd.Timestamp)):
        if val.hour == 0 and val.minute == 0 and val.second == 0:
            return val.strftime("%Y-%m-%d")
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, dt.date):
        return val.isoformat()
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return normalize_vi_text(val)


def _coerce_bool_series(s: pd.Series) -> pd.Series:
    """Coerce mixed bool/string/null values to strict Python bool (prevents string concat bugs)."""
    out: List[bool] = []
    for v in s.tolist():
        if _is_blank(v):
            out.append(False)
        elif isinstance(v, (bool, np.bool_)):
            out.append(bool(v))
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out.append(bool(v))
        else:
            low = str(v).strip().lower()
            out.append(low in {"true", "1", "yes", "y", "có", "co"})
    return pd.Series(out, index=s.index, dtype="bool")


def _infer_year_from_names(file_name: str, sheet_name: str) -> Optional[int]:
    for txt in (sheet_name, file_name):
        m = _SHEET_YEAR_RE.search(txt)
        if m:
            return int(m.group(1))
        m2 = _SHEET_SHORT_YM_RE.search(txt)
        if m2:
            return 2000 + int(m2.group(1))
    return None


def _dedupe_columns(cols: Sequence[str]) -> List[str]:
    seen: Dict[str, int] = {}
    out: List[str] = []
    for i, raw in enumerate(cols):
        base = normalize_vi_text(raw) or f"col_{i + 1}"
        # Avoid colliding with internal meta prefixes
        if base.startswith("__") and base not in {"__source_file", "__source_sheet", "__source_row"}:
            base = f"col{base}"
        count = seen.get(base, 0)
        if count == 0:
            seen[base] = 1
            out.append(base)
        else:
            seen[base] = count + 1
            out.append(f"{base}_{count + 1}")
    return out


def _looks_like_merged_subheader(header_row: List[str], next_row: List[str]) -> bool:
    if not next_row:
        return False
    non_empty = [c for c in next_row if c]
    if len(non_empty) < 2:
        return False
    # Subheader cells should be short labels, not dates or large formatted amounts
    if any(parse_vn_date(c) is not None or parse_vn_number(c) is not None for c in non_empty):
        return False
    has_blank_in_header = any(c == "" for c in header_row[: len(next_row)])
    return has_blank_in_header and all(len(c) <= 40 for c in non_empty)


def _extract_table_from_raw_grid(
    raw_rows: List[List[Any]],
    source_file: str,
    source_sheet: str,
) -> Optional[pd.DataFrame]:
    if not raw_rows:
        return None
    str_rows = [[_cell_str(c) for c in row] for row in raw_rows]
    # Trim trailing empty columns per row while finding active width
    max_width = max((len(r) for r in str_rows), default=0)
    if max_width == 0:
        return None
    # Trim globally empty trailing columns
    last_non_empty_col = -1
    for r in str_rows:
        for ci in range(len(r) - 1, -1, -1):
            if r[ci] != "":
                last_non_empty_col = max(last_non_empty_col, ci)
                break
    if last_non_empty_col < 0:
        return None
    width = last_non_empty_col + 1
    grid = [r[:width] + [""] * max(0, width - len(r)) for r in str_rows]

    # Active width across typical body rows (80th percentile non-empty width)
    row_widths = [max((i + 1 for i, c in enumerate(r) if c != ""), default=0) for r in grid]
    non_zero_widths = sorted(w for w in row_widths if w > 0)
    if not non_zero_widths:
        return None
    target_width = non_zero_widths[int(0.8 * (len(non_zero_widths) - 1))]
    min_header_cells = 1 if target_width == 1 else max(2, int(0.7 * target_width))

    header_idx: Optional[int] = None
    for idx, r in enumerate(grid[:30]):
        filled = sum(1 for c in r[:target_width] if c != "")
        if filled >= min_header_cells:
            header_idx = idx
            break
    if header_idx is None:
        # Fallback to first non-empty row
        for idx, r in enumerate(grid):
            if any(c != "" for c in r):
                header_idx = idx
                break
    if header_idx is None:
        return None

    header_row = grid[header_idx]
    data_start = header_idx + 1
    if data_start < len(grid) and _looks_like_merged_subheader(header_row, grid[data_start]):
        sub = grid[data_start]
        combined: List[str] = []
        last_parent = ""
        for p, s in zip(header_row, sub):
            if p:
                last_parent = p
            if p and s:
                combined.append(f"{p} - {s}")
            elif s and last_parent:
                combined.append(f"{last_parent} - {s}")
            else:
                combined.append(p or s)
        header_row = combined
        data_start += 1

    # Keep only columns that have a non-empty header OR non-empty data
    keep_indices = [
        ci
        for ci in range(width)
        if header_row[ci] != "" or any(r[ci] != "" for r in grid[data_start:])
    ]
    if not keep_indices:
        return None

    columns = _dedupe_columns([header_row[ci] for ci in keep_indices])
    records: List[Dict[str, Any]] = []
    for raw_idx in range(data_start, len(grid)):
        r = grid[raw_idx]
        vals = [r[ci] for ci in keep_indices]
        if not any(v != "" for v in vals):
            continue
        rec = {col: (val if val != "" else None) for col, val in zip(columns, vals)}
        rec["__source_file"] = source_file
        rec["__source_sheet"] = source_sheet
        rec["__source_row"] = raw_idx + 1
        records.append(rec)

    if not records:
        return None
    return pd.DataFrame.from_records(records)


def _read_excel_sheets(path: Path, warnings: List[str]) -> List[Tuple[str, pd.DataFrame]]:
    sheets: List[Tuple[str, pd.DataFrame]] = []
    # Prefer python_calamine for speed; fallback to openpyxl
    try:
        from python_calamine import CalamineWorkbook  # type: ignore

        wb = CalamineWorkbook.from_path(str(path))
        for sname in wb.sheet_names:
            try:
                raw_rows = wb.get_sheet_by_name(sname).to_python(skip_empty_area=False)
                df = _extract_table_from_raw_grid(raw_rows, path.name, sname)
                if df is not None and not df.empty:
                    sheets.append((sname, df))
            except Exception as exc:
                warnings.append(f"{path.name}:{sname}: lỗi đọc sheet calamine ({exc})")
        return sheets
    except ImportError:
        pass
    except Exception as exc:
        warnings.append(f"{path.name}: fallback sang openpyxl do lỗi calamine ({exc})")

    import openpyxl  # type: ignore

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        for sname in wb.sheetnames:
            try:
                ws = wb[sname]
                raw_rows = [list(row) for row in ws.iter_rows(values_only=True)]
                df = _extract_table_from_raw_grid(raw_rows, path.name, sname)
                if df is not None and not df.empty:
                    sheets.append((sname, df))
            except Exception as exc:
                warnings.append(f"{path.name}:{sname}: lỗi đọc sheet openpyxl ({exc})")
    finally:
        wb.close()
    return sheets


def _read_csv_table(path: Path, warnings: List[str]) -> Optional[pd.DataFrame]:
    for enc in ("utf-8-sig", "cp1258", "latin-1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                raw_rows = list(csv.reader(f))
            return _extract_table_from_raw_grid(raw_rows, path.name, "csv")
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            warnings.append(f"{path.name}: lỗi đọc CSV ({exc})")
            return None
    warnings.append(f"{path.name}: không decode được encoding CSV")
    return None


def _read_sqlite_tables(path: Path, warnings: List[str]) -> List[Tuple[str, pd.DataFrame]]:
    out: List[Tuple[str, pd.DataFrame]] = []
    con = open_sqlite_ro(path)
    try:
        names = [
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        for tname in names:
            try:
                df = pd.read_sql_query(f'SELECT * FROM "{tname}"', con)
                if df.empty:
                    continue
                df.columns = _dedupe_columns([str(c) for c in df.columns])
                df["__source_file"] = path.name
                df["__source_sheet"] = tname
                df["__source_row"] = np.arange(1, len(df) + 1, dtype=np.int64)
                out.append((tname, df))
            except Exception as exc:
                warnings.append(f"{path.name}:{tname}: lỗi đọc bảng SQLite ({exc})")
    finally:
        con.close()
    return out


def _detect_date_columns(df: pd.DataFrame, data_cols: Sequence[str], default_year: Optional[int]) -> List[str]:
    date_cols: List[str] = []
    for col in data_cols:
        norm = normalize_col_name(col)
        name_looks_date = any(h in norm for h in _DATE_NAME_HINTS)
        if not name_looks_date and (
            _is_id_or_code_column(col) or any(nh in norm for nh in _NON_DATE_COL_HINTS)
        ):
            continue
        non_null = [v for v in df[col].tolist()[:500] if not _is_blank(v)]
        if not non_null:
            continue
        parsed_ok = 0
        for v in non_null:
            s_val = str(v).strip()
            is_bare_number = isinstance(v, (int, float)) or bool(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", s_val))
            if is_bare_number and not name_looks_date:
                # Never treat bare numbers (e.g., 30k-70k VND coffee prices) as Excel serial dates without date column name
                continue
            if is_bare_number and not re.fullmatch(r"[3-6]\d{4}(?:\.\d+)?", s_val):
                continue
            if parse_vn_date(v, default_year=default_year) is not None:
                parsed_ok += 1
        ratio = parsed_ok / len(non_null)
        if (name_looks_date and ratio >= 0.35) or ratio >= 0.70:
            date_cols.append(col)
    return date_cols


def _detect_numeric_candidate_cols(df: pd.DataFrame, data_cols: Sequence[str], date_cols: Sequence[str]) -> List[str]:
    num_cols: List[str] = []
    date_set = set(date_cols)
    for col in data_cols:
        if col in date_set:
            continue
        norm = normalize_col_name(col)
        if is_pii_column_name(col) or _is_id_or_code_column(col):
            continue
        non_null = [v for v in df[col].tolist()[:500] if not _is_blank(v)]
        if not non_null:
            continue
        # Skip leading-zero codes
        if any(_LEADING_ZERO_CODE_RE.match(str(v).strip()) for v in non_null[:50]):
            continue
        ok = sum(1 for v in non_null if parse_vn_number(v) is not None)
        if ok / len(non_null) >= 0.60:
            num_cols.append(col)
    return num_cols


def _split_non_data_rows(
    df: pd.DataFrame,
    data_cols: Sequence[str],
    date_cols: Sequence[str],
    num_cols: Sequence[str],
    default_year: Optional[int],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Separate repeated headers, text footers, arithmetic subtotals, and date-shape outliers."""
    if df.empty or not data_cols:
        return df.copy(), df.iloc[0:0].copy()

    n = len(df)
    reasons: List[Optional[str]] = [None] * n
    norm_headers = [normalize_for_match(c) for c in data_cols]

    # Pre-parse numeric & date matrices for linear running-sum subtotal detection
    primary_date_col = date_cols[0] if date_cols else None
    date_index = list(data_cols).index(primary_date_col) if primary_date_col else None
    parsed_dates: List[Optional[str]] = (
        [parse_vn_date(v, default_year=default_year) for v in df[primary_date_col].tolist()]
        if primary_date_col
        else [None] * n
    )
    num_matrix: Dict[str, List[Optional[float]]] = {
        col: [float(x) if (x := parse_vn_number(v)) is not None else None for v in df[col].tolist()]
        for col in num_cols
    }

    # Pick strongest additive numeric column (prefer revenue/amount/total-like names, else first numeric col)
    amount_cols = [
        c
        for c in num_cols
        if any(k in normalize_col_name(c) for k in ("tien", "doanhthu", "thanhtien", "tong", "giatri", "amount", "total", "soluong"))
    ] or list(num_cols[:2])

    running_since_last: Dict[str, float] = {c: 0.0 for c in amount_cols}
    running_since_start: Dict[str, float] = {c: 0.0 for c in amount_cols}
    rows_since_last = 0
    rows_since_start = 0

    item_col_indices = {
        ci
        for ci, c in enumerate(data_cols)
        if any(h in normalize_col_name(c) for h in _ITEM_NAME_HINTS)
    }

    rows_vals = df[list(data_cols)].values.tolist()
    for i, row in enumerate(rows_vals):
        non_empty_indices = [ci for ci, v in enumerate(row) if not _is_blank(v)]
        if not non_empty_indices:
            reasons[i] = "empty_row"
            continue

        # 1. Repeated header row
        matched_headers = sum(
            1 for ci in non_empty_indices if normalize_for_match(_cell_str(row[ci])) == norm_headers[ci]
        )
        if matched_headers >= max(2, int(0.6 * len(data_cols))):
            reasons[i] = "repeated_header"
            continue

        # 2. Explicit total / footer keyword row (when date is missing or non-date text)
        row_texts = [_cell_str(row[ci]) for ci in non_empty_indices]
        if len(row_texts) == 1 and len(data_cols) >= 3 and _NOTE_FOOTER_RE.match(row_texts[0]):
            reasons[i] = "note_footer"
            continue
        has_total_kw = any(_TOTAL_KEYWORD_RE.match(txt) for txt in row_texts)
        date_is_missing = primary_date_col is None or parsed_dates[i] is None
        date_raw_nonempty = date_index is not None and not _is_blank(row[date_index])
        if has_total_kw and (date_is_missing or len(non_empty_indices) <= max(2, len(data_cols) // 2)):
            reasons[i] = "summary_keyword_row"
            for c in amount_cols:
                running_since_last[c] = 0.0
            rows_since_last = 0
            continue

        # 3. Date column shape outlier (unparseable non-empty text in a strict date column)
        if date_raw_nonempty and parsed_dates[i] is None:
            reasons[i] = "invalid_date_footer_or_outlier"
            continue

        # 4. Arithmetic subtotal / total scan (sparse row without date & without item text matching running sum >= 2 rows)
        has_non_total_item = any(
            ci in item_col_indices and not _TOTAL_KEYWORD_RE.match(_cell_str(row[ci]))
            for ci in non_empty_indices
        )
        is_sparse = len(non_empty_indices) <= max(2, len(data_cols) // 2)
        if date_is_missing and is_sparse and not has_non_total_item and amount_cols:
            is_subtotal = False
            for c in amount_cols:
                val = num_matrix[c][i]
                if val is None or val <= 0:
                    continue
                s_last = running_since_last[c]
                s_start = running_since_start[c]
                tol = max(1.0, 0.005 * abs(val))
                if (rows_since_last >= 2 and s_last > 0 and abs(val - s_last) <= tol) or (
                    rows_since_start >= 2 and s_start > 0 and abs(val - s_start) <= tol
                ):
                    is_subtotal = True
                    break
            if is_subtotal:
                reasons[i] = "arithmetic_subtotal"
                for c in amount_cols:
                    running_since_last[c] = 0.0
                rows_since_last = 0
                continue

        # Valid data row -> accumulate running sums
        rows_since_last += 1
        rows_since_start += 1
        for c in amount_cols:
            val = num_matrix[c][i]
            if val is not None:
                running_since_last[c] += val
                running_since_start[c] += val

    mask_excl = pd.Series([r is not None for r in reasons], index=df.index)
    clean_df = df.loc[~mask_excl].copy().reset_index(drop=True)
    excl_df = df.loc[mask_excl].copy()
    if not excl_df.empty:
        excl_df["__exclude_reason"] = [r for r in reasons if r is not None]
        excl_df = excl_df.reset_index(drop=True)
    return clean_df, excl_df


def _detect_order_key_col(df: pd.DataFrame, data_cols: Sequence[str]) -> Optional[str]:
    names = {c: normalize_col_name(c) for c in data_cols}
    for hints in (_ORDER_KEY_PRIMARY_HINTS, _ORDER_KEY_SECONDARY_HINTS):
        for col, name in names.items():
            if name in hints and df[col].dropna().astype(str).str.strip().ne("").any():
                return col

    # STT usually numbers lines. Accept it only in a sales ledger with shared
    # order fields or an installment schedule, with evidence of grouped rows.
    stt = next((c for c, n in names.items() if n == "stt"), None)
    fields = set(names.values())
    sales = (fields & {"hang", "tenhang", "mathang", "sanpham", "hangban"}
             and fields & {"thanhtien", "amount", "tienhang"}
             and fields & {"khachtra", "tongdon", "tongphieu", "tongthanhtoan"})
    installments = {"soky", "dagop", "ngaygop"}.issubset(fields)
    if not stt or not (sales or installments) or not fields & _ORDER_DATES:
        return None
    ids = df[stt].replace(r"^\s*$", None, regex=True)
    if ids.notna().any() and (ids.isna().any() or (ids.notna() & ids.eq(ids.shift())).any()):
        # A recurring line number across independent orders is not an order key.
        groups = [df[s] for s in ("__source_file", "__source_sheet") if s in df]
        for c, n in names.items():
            # Only compare formatting-independent evidence. Dedup itself
            # still compares every original cell, including accents and units.
            values = df[c]
            if n in {"khach", "tenkhach", "khachhang"}:
                values = values.map(normalize_col_name, na_action="ignore")
            elif n in {"khachtra", "tongdon", "tongphieu", "tongthanhtoan"}:
                values = values.map(parse_vn_number, na_action="ignore")
            elif n not in _ORDER_DATES:
                continue
            if values.groupby([*groups, ids], sort=False).nunique().gt(1).any():
                return None
        return stt
    return None


def _add_continuation_and_fill_columns(
    df: pd.DataFrame,
    data_cols: Sequence[str],
    warnings: List[str],
    date_cols: Sequence[str] = (),
) -> Tuple[pd.DataFrame, List[str]]:
    """Inherit only order attributes within a contiguous order in one source sheet."""
    df["__continuation_line"] = False
    key = _detect_order_key_col(df, data_cols)
    if key is None or len(df) < 2:
        return df, []

    names = {c: normalize_col_name(c) for c in data_cols}
    order_dates = [c for c in date_cols if names[c] in _ORDER_DATES]
    attrs = [
        c for c, n in names.items()
        if c in order_dates or n in _ORDER_ATTRS or n in {"tongdon", "tongphieu", "tongthanhtoan"}
        or _is_order_status(n) or _is_status_note(c, df[c])
    ]
    source = [df["__source_file"], df["__source_sheet"]]
    ids = df[key].mask(df[key].map(_is_blank))
    # A standalone row with neither an item nor a payment is not a new line
    # of the previous order. Leading blanks in each sheet stay unassigned.
    details = [c for c, n in names.items() if n in {"hang", "hangban", "sl", "slban", "qty", "dagop", "datra"}
               or any(h in n for h in _ITEM_NAME_HINTS)]
    orphan = pd.Series(False, index=df.index)
    if ids.isna().any():
        if details:
            orphan |= ids.isna() & ~df[details].notna().any(axis=1)
        for col in order_dates:
            day = df[col]
            orphan |= ids.isna() & day.notna() & day.ne(day.where(ids.notna()).groupby(source).ffill())
    effective = ids.groupby([*source, orphan.cumsum()], sort=False).ffill()
    same = effective.notna() & effective.eq(effective.shift())
    for part in source:
        same &= part.eq(part.shift())
    if not same.any():
        return df, []

    # Explicit repeated IDs can also have sparse headers (e.g. fee lines
    # and repayments). Never use a missing quantity or price as an anchor.
    group = (~same).cumsum()
    inherited = same & ids.isna()
    filled_cols: List[str] = []
    if inherited.any():
        df[f"{key}__filled"] = effective
        filled_cols.append(key)
    for col in attrs:
        try:
            raw = df[col].mask(df[col].map(_is_blank))
            missing = same & raw.isna()
            if not missing.any() or not raw.notna().any():
                continue
            grouped = raw.groupby(group, sort=False)
            # Use only the first row of a group, never a later non-empty cell.
            first = raw.where(~same).groupby(group, sort=False).ffill()
            can_fill = missing & first.notna() & grouped.transform("nunique").eq(1)
            if not can_fill.any():
                continue
            df[f"{col}__filled"] = raw.where(~can_fill, first)
            filled_cols.append(col)
            inherited |= can_fill
        except Exception as exc:
            warnings.append(f"Lỗi tạo {col}__filled: {exc}")
    df["__continuation_line"] = inherited.astype(bool)
    return df, filled_cols


def _add_companion_columns(
    df: pd.DataFrame,
    data_cols: Sequence[str],
    warnings: List[str],
) -> pd.DataFrame:
    """Add lossless date, number/unit, item variant, and duplicate-row companion columns."""
    if df.empty:
        df["__continuation_line"] = pd.Series(dtype="bool")
        df["__repeat_of_earlier_row"] = pd.Series(dtype="bool")
        return df

    # Row-wise inferred year per sheet
    sheet_years: List[Optional[int]] = [
        _infer_year_from_names(str(sf), str(ss))
        for sf, ss in zip(df["__source_file"].tolist(), df["__source_sheet"].tolist())
    ]

    # 1. Dates (preserve `<col>__raw`, store ISO in `<col>`)
    default_year_sample = next((y for y in sheet_years if y is not None), None)
    date_cols = _detect_date_columns(df, data_cols, default_year_sample)
    for col in date_cols:
        try:
            raw_vals = df[col].tolist()
            raw_strs = [_cell_str(v) if not _is_blank(v) else None for v in raw_vals]
            iso_dates = [
                parse_vn_date(v, default_year=yr) if not _is_blank(v) else None
                for v, yr in zip(raw_vals, sheet_years)
            ]
            iso_dts = [
                parse_vn_datetime(v, default_year=yr) if not _is_blank(v) else None
                for v, yr in zip(raw_vals, sheet_years)
            ]
            has_time = any(d is not None and not d.endswith("00:00:00") for d in iso_dts)
            df[f"{col}__raw"] = raw_strs
            df[col] = iso_dates
            if has_time:
                df[f"{col}__datetime"] = iso_dts
        except Exception as exc:
            warnings.append(f"Cảnh báo parse ngày cột `{col}`: {exc}")

    # 2. Continuation lines & forward-filled group columns (after date parsing so `<date>__filled` is ISO)
    df, _ = _add_continuation_and_fill_columns(df, data_cols, warnings, date_cols=date_cols)

    # 3. Numbers & Qty+Unit companions
    date_set = set(date_cols)
    for col in data_cols:
        if col in date_set or is_pii_column_name(col):
            continue
        norm = normalize_col_name(col)
        if _is_id_or_code_column(col):
            continue
        vals = df[col].tolist()
        non_null = [v for v in vals if not _is_blank(v)]
        if not non_null:
            continue
        if any(_LEADING_ZERO_CODE_RE.match(str(v).strip()) for v in non_null[:50]):
            continue

        try:
            parsed_nums = [parse_vn_number(v) if not _is_blank(v) else None for v in vals]
            num_ratio = sum(1 for x in parsed_nums if x is not None) / len(non_null)
            already_numeric = pd.api.types.is_numeric_dtype(df[col])

            if num_ratio >= 0.50:
                if not already_numeric:
                    df[f"{col}__number"] = pd.to_numeric(parsed_nums, errors="coerce")
                continue

            # Check quantity + unit (e.g. "1 hộp", "2.5 kg")
            qty_pairs = [parse_qty_and_unit(v) if not _is_blank(v) else (None, None) for v in vals]
            unit_hits = [
                (q, u)
                for q, u in qty_pairs
                if q is not None and u is not None and u.lower() not in _CURRENCY_WORDS
            ]
            if len(unit_hits) / len(non_null) >= 0.40:
                df[f"{col}__number"] = pd.to_numeric([q for q, _ in qty_pairs], errors="coerce")
                df[f"{col}__unit"] = [
                    u if (u is not None and u.lower() not in _CURRENCY_WORDS) else None for _, u in qty_pairs
                ]
        except Exception as exc:
            warnings.append(f"Cảnh báo parse số/đơn vị cột `{col}`: {exc}")

    # 4. Product/item normalization (`__base`, `__addons`, `__items`)
    for col in data_cols:
        norm = normalize_col_name(col)
        if is_pii_column_name(col) or not any(h in norm for h in _ITEM_NAME_HINTS):
            continue
        try:
            raw_items = [_cell_str(v) if not _is_blank(v) else None for v in df[col].tolist()]
            stripped_names: List[Optional[str]] = []
            addons_col: List[Optional[str]] = []
            has_any_addon = False
            for txt in raw_items:
                if txt is None:
                    stripped_names.append(None)
                    addons_col.append(None)
                    continue
                m_plus = _ADDON_PLUS_PRICE_RE.match(txt)
                if m_plus:
                    stripped_names.append(m_plus.group(1).strip())
                    addons_col.append(m_plus.group(2).strip())
                    has_any_addon = True
                    continue
                m_par = _ADDON_PAREN_RE.match(txt)
                if m_par:
                    stripped_names.append(m_par.group(1).strip())
                    addons_col.append(m_par.group(2).strip())
                    has_any_addon = True
                    continue
                stripped_names.append(txt)
                addons_col.append(None)

            # Canonicalize spelling/accent variants to most frequent (accented preferred on tie)
            by_norm: Dict[str, Counter[str]] = defaultdict(Counter)
            for s in stripped_names:
                if s:
                    key = normalize_col_name(s) or normalize_for_match(s)
                    by_norm[key][s] += 1
            canon_map = {
                k: max(cnt.items(), key=lambda kv: (kv[1], sum(1 for ch in kv[0] if ord(ch) > 127)))[0]
                for k, cnt in by_norm.items()
                if k
            }
            base_vals = [
                canon_map.get(normalize_col_name(s) or normalize_for_match(s), s) if s else None
                for s in stripped_names
            ]
            distinct_raw = {s for s in stripped_names if s}
            distinct_base = {b for b in base_vals if b}
            if len(distinct_base) < len(distinct_raw) or has_any_addon:
                df[f"{col}__base"] = base_vals
            if has_any_addon:
                df[f"{col}__addons"] = addons_col

            # Multi-item cell splitting ("A + B" where both appear standalone)
            standalone_norm = {normalize_for_match(s) for s in distinct_raw if "+" not in s}
            split_lists: List[Optional[str]] = []
            split_hits = 0
            for s in stripped_names:
                if s and "+" in s:
                    parts = [p.strip() for p in s.split("+") if p.strip()]
                    if len(parts) >= 2 and all(normalize_for_match(p) in standalone_norm for p in parts):
                        split_lists.append(json.dumps(parts, ensure_ascii=False))
                        split_hits += 1
                        continue
                split_lists.append(None)
            if split_hits > 0:
                df[f"{col}__items"] = split_lists
        except Exception as exc:
            warnings.append(f"Cảnh báo chuẩn hóa item cột `{col}`: {exc}")

    # 5. Exact duplicate flag within keyed orders (`__repeat_of_earlier_row`)
    order_key = _detect_order_key_col(df, data_cols)
    if order_key is not None:
        key_series = df[f"{order_key}__filled"] if f"{order_key}__filled" in df.columns else df[order_key]
        check_cols = [c for c in data_cols if c != order_key]
        if check_cols:
            # Only consider rows with non-null order key
            # Day-only ISO values can hide distinct times of sale.
            raw_cols = [f"{c}__raw" if f"{c}__raw" in df else c for c in check_cols]
            temp = df[raw_cols].copy()
            if normalize_col_name(order_key) == "stt":
                # Local sequence numbers may restart in each monthly ledger.
                temp["__source_file"] = df["__source_file"]
                temp["__source_sheet"] = df["__source_sheet"]
            temp["__k__"] = key_series
            has_key = ~temp["__k__"].map(_is_blank)
            dup = pd.Series(False, index=df.index, dtype="bool")
            if has_key.any():
                dup.loc[has_key] = temp.loc[has_key].duplicated(keep="first")
            df["__repeat_of_earlier_row"] = _coerce_bool_series(dup)
        else:
            df["__repeat_of_earlier_row"] = False
    else:
        df["__repeat_of_earlier_row"] = False

    return df


def _finalize_for_parquet(df: pd.DataFrame, warnings: List[str]) -> pd.DataFrame:
    """Ensure every column has a clean PyArrow-compatible dtype (never mixed bool/str)."""
    out = df.copy()
    for col in list(out.columns):
        if col in {"__continuation_line", "__repeat_of_earlier_row"}:
            out[col] = _coerce_bool_series(out[col])
            continue
        series = out[col]
        if pd.api.types.is_bool_dtype(series):
            out[col] = _coerce_bool_series(series)
            continue
        if series.dtype == object:
            # Check if column contains booleans or 'true'/'false' strings mixed with nulls (Fuho 43-question trap)
            non_null = [v for v in series.tolist() if not _is_blank(v)]
            if non_null and all(
                isinstance(v, (bool, np.bool_)) or str(v).strip().lower() in {"true", "false"}
                for v in non_null
            ):
                out[col] = _coerce_bool_series(series)
                continue
            # Convert mixed object column safely to UTF-8 strings (preserving numeric cols separately)
            try:
                out[col] = [None if _is_blank(v) else _cell_str(v) for v in series.tolist()]
            except Exception as exc:
                warnings.append(f"Cảnh báo ép kiểu cột `{col}`: {exc}")
                out[col] = series.astype(str)
    return out


def _header_amount_note(df: pd.DataFrame, names: Dict[str, str]) -> Optional[str]:
    """Compare amounts once per order after removing exact duplicate headers."""
    def number_col(aliases: set[str]) -> Optional[str]:
        for col, name in names.items():
            if name in aliases:
                candidate = f"{col}__number" if f"{col}__number" in df else col
                if pd.api.types.is_numeric_dtype(df[candidate]):
                    return candidate
        return None

    goods = number_col({"giatrihang", "tienhang", "tongtienhang", "giatrihanghoa"})
    payable = number_col(set(_HEADER_TOTAL_HINTS) | {"phaithu", "khachphaitra"})
    if not goods or not payable:
        return None
    amounts = df[[goods, payable]].dropna()
    different = int((amounts[goods].sub(amounts[payable]).abs() > 1e-3).sum())
    if amounts.empty or different / len(amounts) < 0.02:
        return None
    return (
        f"CẢNH BÁO DOANH THU VS TỔNG THANH TOÁN — {different}/{len(amounts)} đơn khác số tiền. "
        f"Doanh thu, tiền bán (§1) dùng `{goods}` trước giảm cả đơn, không gồm phí giao. "
        f"Dùng `{payable}` cho tổng phải trả khi tính nợ (§4)."
    )


def _detect_structural_traps(df: pd.DataFrame, data_cols: Sequence[str]) -> List[str]:
    notes: List[str] = []
    names = {c: normalize_col_name(c) for c in data_cols}
    fields = set(names.values())
    for col in data_cols:
        if _is_status_note(col, df[col]):
            status = f"{col}__filled" if f"{col}__filled" in df else col
            notes.append(
                f"TRẠNG THÁI TRONG GHI CHÚ — kiểm tra `{status}` trên cả đơn (§8). "
                "Nếu không có cột trạng thái riêng, ghi chú trống sau khi điền thuộc đơn hoàn thành. "
                "Giữ cả NULL khi lọc loại huỷ/trả bằng SQL (COALESCE)."
            )
    if {"ghitat", "tenhang"} <= fields:
        notes.append("Tra cả cách ghi tắt và tên đầy đủ sau chuẩn hoá hoa/thường. Gộp về tên chuẩn trước khi lấy loại, hãng và dòng máy.")
    if {"hoten", "hoahong"} <= fields:
        notes.append("Đối chiếu tên gọi của thợ với họ tên trong bảng này. Chỉ ghép theo tên cuối nếu xác định duy nhất một người.")
    if {"no", "datra", "ngaytra"} <= fields:
        notes.append("Sổ nợ — lấy nợ gốc một lần mỗi đơn, trừ từng khoản theo ngày trả đến ngày hỏi. Kiểm tra mã tham chiếu trong ghi chú và sổ góp riêng nếu có.")
    order_key = _detect_order_key_col(df, data_cols)
    if order_key is not None:
        key_col = f"{order_key}__filled" if f"{order_key}__filled" in df.columns else order_key
        if "__repeat_of_earlier_row" in df and df["__repeat_of_earlier_row"].any():
            df = df.loc[~df["__repeat_of_earlier_row"]]
        key_vals = df[key_col]
        n_unique_orders = int(key_vals.dropna().nunique())
        if n_unique_orders == len(df):
            amount_note = _header_amount_note(df, names)
            if amount_note:
                notes.append(amount_note)
        if {"soky", "dagop", "ngaygop", "tratruoc"} <= fields:
            notes.append(
                f"TRẢ GÓP (§4, §6) — mỗi `{key_col}` tính gốc một lần ở dòng mua đến hết ngày hỏi "
                "(giá trừ trả trước, kiểm tra với số kỳ × góp mỗi kỳ). Trừ mọi lần đã góp theo ngày góp "
                "đến hết ngày hỏi, kể cả dòng đầu. Giữ cả hợp đồng chưa góp và kỳ chưa tới hạn khi tính dư nợ."
            )
        for col, name in names.items():
            if name not in {"sl", "slban", "soluong", "soluongban", "qty"}:
                continue
            qty = f"{col}__number" if f"{col}__number" in df else col
            if pd.api.types.is_numeric_dtype(df[qty]) and (df[qty] < 0).any():
                notes.append(
                    f"Có số lượng âm trong `{qty}`. Nếu README quy định đây là dòng trả, tìm mã `{key_col}` "
                    "trên toàn sổ trước khi lọc kỳ và bỏ cả đơn khỏi doanh thu. Quy đổi theo cột đơn vị từng dòng, "
                    "đọc cả README và bảng quy đổi, kể cả khi ô số lượng chỉ ghi số."
                )
        # Detect multi-row delivery batch grain (e.g. VLXD delivery tables with (order_id, Lần giao))
        batch_col = next(
            (c for c in data_cols if any(h in normalize_col_name(c) for h in _DELIVERY_BATCH_HINTS)),
            None,
        )
        if batch_col is not None and n_unique_orders > 0:
            n_batches = int(df[[key_col, batch_col]].dropna().drop_duplicates().shape[0])
            if n_batches > 0 and len(df) > n_batches * 1.05:
                notes.append(
                    f"CẢNH BÁO ĐỘ CHI TIẾT ĐỢT GIAO (GRAIN): bảng ghi từng dòng mặt hàng trong mỗi đợt giao "
                    f"({len(df)} dòng cho {n_batches} đợt giao duy nhất theo cặp (`{key_col}`, `{batch_col}`) và {n_unique_orders} mã đơn). "
                    f"Khi đếm số đợt giao (Rulebook §6 VLXD), PHẢI đếm cặp duy nhất (`{key_col}`, `{batch_col}`), KHÔNG đếm số dòng (`COUNT(*)`)!"
                )
        elif n_unique_orders > 0 and len(df) > n_unique_orders * 1.05:
            notes.append(
                f"LƯU Ý ĐỘ CHI TIẾT BẢNG (GRAIN): mỗi dòng là 1 dòng chi tiết — có {n_unique_orders} mã đơn duy nhất (`{key_col}`) trên {len(df)} dòng. "
                f"Khi đếm số đơn phải dùng `nunique()` / `COUNT(DISTINCT \"{key_col}\")`, không đếm số dòng."
            )

        multi_orders = key_vals.value_counts()
        multi_ids = set(multi_orders[multi_orders >= 2].index.tolist())
        if len(multi_ids) >= 3:
            sub = df[df[key_col].isin(multi_ids)]
            for col in data_cols:
                num_col = f"{col}__number" if f"{col}__number" in df.columns else col
                if not pd.api.types.is_numeric_dtype(df[num_col]):
                    continue
                grouped = sub.groupby(key_col, dropna=True)[num_col].agg(["nunique", "max", "count"])
                valid_g = grouped[(grouped["count"] >= 2) & (grouped["max"] > 0)]
                if len(valid_g) >= 3 and float((valid_g["nunique"] == 1).mean()) >= 0.75:
                    notes.append(
                        f"CẢNH BÁO CỘT LẶP THEO ĐƠN (`{col}`): có cùng giá trị lặp lại trên mọi dòng của >=75% đơn nhiều dòng — hãy kiểm tra xem đây là tổng cả đơn hay tiền từng dòng trước khi SUM."
                    )

    # Detect non-item fee/voucher/discount lines inside product columns
    for col in data_cols:
        norm = normalize_col_name(col)
        if not any(h in norm for h in _ITEM_NAME_HINTS):
            continue
        vals = [_cell_str(v) for v in df[col].tolist() if not _is_blank(v)]
        fee_hits = sorted({v for v in vals if _NON_ITEM_FEE_RE.search(v)})
        if fee_hits:
            sample_fees = ", ".join(repr(x) for x in fee_hits[:8])
            notes.append(
                f"CẢNH BÁO DÒNG PHÍ/VOUCHER trong `{col}` (VD {sample_fees}). "
                "Khi tính doanh thu (§1, §3), tách voucher, dùng điểm, phí ship khỏi hàng bán. "
                "Phí phục vụ vẫn tính doanh thu nhưng không xếp hạng. Dùng ngày và trạng thái của đơn khi hỏi riêng các khoản này."
            )
    return notes


def _detect_cross_table_traps(tables_by_name: Dict[str, Tuple[pd.DataFrame, List[str]]]) -> List[str]:
    """Detect cross-table accounting invariants (header total vs line sum, historical debt vs payment ledger)."""
    notes: List[str] = []
    if len(tables_by_name) < 2:
        return notes

    header_tables: List[Dict[str, Any]] = []
    detail_tables: List[Dict[str, Any]] = []
    payment_tables: List[str] = []
    combined_ledgers: List[Tuple[str, str, str]] = []

    for tname, (df, data_cols) in tables_by_name.items():
        if df.empty:
            continue
        tnorm = normalize_col_name(tname)
        okey = _detect_order_key_col(df, data_cols)
        key_col = (f"{okey}__filled" if f"{okey}__filled" in df.columns else okey) if okey else None
        date_cols = [c for c in data_cols if f"{c}__raw" in df.columns]

        # Check payment ledger table
        if any(h in tnorm for h in _PAYMENT_LEDGER_TABLE_HINTS) and date_cols:
            payment_tables.append(tname)

        if key_col is None:
            continue
        n_uniq = int(df[key_col].dropna().nunique())
        if n_uniq < 3:
            continue

        # Order header table (~1 row per order)
        if n_uniq / len(df) >= 0.95 and not any(h in tnorm for h in _PAYMENT_LEDGER_TABLE_HINTS):
            total_col: Optional[str] = None
            for col in data_cols:
                cn = normalize_col_name(col)
                if any(ex in cn for ex in _HEADER_TOTAL_EXCLUDE_HINTS):
                    continue
                if cn in {"thanhtien", "phaithu"} or any(h in cn for h in _HEADER_TOTAL_HINTS):
                    cand = f"{col}__number" if f"{col}__number" in df.columns else col
                    if pd.api.types.is_numeric_dtype(df[cand]):
                        total_col = cand
                        break
            snap_cols = [
                col for col in data_cols if any(h in normalize_col_name(col) for h in _DEBT_SNAPSHOT_HINTS)
            ]
            header_tables.append(
                {
                    "name": tname,
                    "df": df,
                    "key_col": key_col,
                    "total_col": total_col,
                    "snap_cols": snap_cols,
                    "keys": set(df[key_col].dropna().astype(str).tolist()),
                }
            )
        # Line-item detail table (>1 row per order)
        elif len(df) > n_uniq * 1.1 and not any(h in tnorm for h in _PAYMENT_LEDGER_TABLE_HINTS):
            names = {normalize_col_name(c): c for c in data_cols}
            if "congno" in names and "tongthanhtoan" in names:
                combined_ledgers.append((tname, key_col, names["tongthanhtoan"]))
            line_col: Optional[str] = None
            for col in data_cols:
                cn = normalize_col_name(col)
                if any(ex in cn for ex in _LINE_AMOUNT_EXCLUDE_HINTS):
                    continue
                if cn in {"cong", "tienban"} or any(h in cn for h in _LINE_AMOUNT_HINTS):
                    cand = f"{col}__number" if f"{col}__number" in df.columns else col
                    if pd.api.types.is_numeric_dtype(df[cand]):
                        line_col = cand
                        break
            if line_col is not None:
                detail_tables.append(
                    {
                        "name": tname,
                        "df": df,
                        "key_col": key_col,
                        "line_col": line_col,
                        "keys": set(df[key_col].dropna().astype(str).tolist()),
                    }
                )

    # 1. Reconcile header total vs deduped line-item sum
    for hdr in header_tables:
        if hdr["total_col"] is None:
            continue
        for det in detail_tables:
            overlap = hdr["keys"] & det["keys"]
            if len(overlap) < max(3, int(0.3 * min(len(hdr["keys"]), len(det["keys"])))):
                continue
            det_df = det["df"]
            if "__repeat_of_earlier_row" in det_df.columns:
                det_df = det_df[~_coerce_bool_series(det_df["__repeat_of_earlier_row"])]
            line_sums = det_df.groupby(det["key_col"], dropna=True)[det["line_col"]].sum()
            hdr_df_uniq = hdr["df"].drop_duplicates(subset=[hdr["key_col"]], keep="first")
            hdr_totals = hdr_df_uniq.set_index(hdr["key_col"])[hdr["total_col"]]
            joined = pd.DataFrame({"hdr": hdr_totals, "lines": line_sums}).dropna()
            if joined.empty:
                continue
            diff_ratio = float(((joined["hdr"] - joined["lines"]).abs() > 1e-3).mean())
            if diff_ratio >= 0.02:
                sum_hdr = int(round(float(joined["hdr"].sum())))
                sum_lines = int(round(float(joined["lines"].sum())))
                notes.append(
                    f"CẢNH BÁO ĐỐI CHIẾU DOANH THU (`{hdr['name']}`.`{hdr['total_col']}` vs `{det['name']}`.`{det['line_col']}`): "
                    f"Cột tổng đơn ở `{hdr['name']}` khác tổng thành tiền các dòng hàng ở `{det['name']}` (sau khi bỏ `__repeat_of_earlier_row`) "
                    f"trên **{diff_ratio * 100:.1f}% đơn** (tổng `{hdr['name']}`={sum_hdr:,} vs tổng `{det['name']}`={sum_lines:,}, do giảm giá cả đơn / voucher / phí ship / VAT). "
                    f"Theo Rulebook §1, **doanh thu / tiền bán** PHẢI cộng từ `{det['name']}`.`{det['line_col']}` (lọc `~__repeat_of_earlier_row`, nối ngày & trạng thái từ `{hdr['name']}`), "
                    f"KHÔNG dùng `{hdr['name']}`.`{hdr['total_col']}`; ngược lại, theo Rulebook §4, **công nợ** tính theo tổng đơn khách phải trả (`{hdr['name']}`.`{hdr['total_col']}`)."
                )

    # 2. Historical debt warning when both snapshot debt columns and payment ledger exist
    if payment_tables:
        pay_str = ", ".join(f"`{p}`" for p in sorted(set(payment_tables)))
        for name, key, total in combined_ledgers:
            notes.append(
                f"CÔNG NỢ TẠI NGÀY QUÁ KHỨ (§4) — trong `{name}`, lấy `{total}` một lần mỗi `{key}`. "
                f"Cộng các lần thu trong {pay_str} đến hết ngày hỏi theo mã đơn rồi nối trái với đơn. "
                "Cột công nợ cuối dữ liệu không phản ánh ngày quá khứ."
            )
        for hdr in header_tables:
            if hdr["snap_cols"]:
                snaps = ", ".join(f"`{c}`" for c in hdr["snap_cols"])
                notes.append(
                    f"CẢNH BÁO CÔNG NỢ TẠI NGÀY QUÁ KHỨ (`as_of_date`): Các cột {snaps} trong `{hdr['name']}` phản ánh trạng thái **cuối toàn bộ dữ liệu**, "
                    f"KHÔNG phải tại `as_of_date` trong quá khứ! Khi tính công nợ đến hết `as_of_date` (Rulebook §4), "
                    f"PHẢI lọc đơn có ngày đặt <= `as_of_date` (không huỷ, bỏ COD & sàn TMĐT; đơn trả hàng vẫn tính nếu còn nợ) "
                    f"rồi lấy tổng đơn trừ tổng tiền đã thu của đơn đó trong {pay_str} có ngày thu <= `as_of_date`."
                )

    return notes


def _format_catalog_md(
    business_id: str,
    table_entries: List[Dict[str, Any]],
    excluded_entries: List[Dict[str, Any]],
    warnings: List[str],
    cross_table_notes: Sequence[str] = (),
) -> str:
    lines: List[str] = [f"# Data Catalog — `{business_id}`", ""]
    lines.append("Các bảng dưới đây được tiền xử lý **không làm mất dữ liệu thô** (Parquet). Giá trị gốc luôn được giữ; các cột `__filled`, `__raw`, `__number`, `__unit`, `__base`, `__addons`, `__items`, `__continuation_line`, `__repeat_of_earlier_row` là cột phụ trợ bổ sung.")
    lines.append("> **Quy tắc dùng cột sạch:** Cột ngày chính đã được chuẩn hóa sang chuẩn ISO `YYYY-MM-DD` (dùng trực tiếp để lọc ngày, **KHÔNG** tự parse lại `*__raw`). Cột số/tiền đã có cột `<col>__number` kiểu số (`int64`/`float64`) — **dùng trực tiếp `<col>__number`**, KHÔNG tự parse lại chuỗi gốc.")
    lines.append("")

    if cross_table_notes:
        lines.append("## Lưu ý đối chiếu liên bảng (QUAN TRỌNG)")
        for note in cross_table_notes:
            lines.append(f"- **{note}**")
        lines.append("")

    if warnings:
        lines.append("## Lưu ý tiền xử lý")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## Bảng dữ liệu chính")
    for entry in table_entries:
        lines.append(f"### `{entry['name']}` (`{entry['file']}`, **{entry['rows']}** dòng)")
        lines.append(f"- Nguồn gộp: {', '.join(entry['sources'])}")
        if entry["repeat_count"] > 0:
            lines.append(
                f"- **CẢNH BÁO DÒNG TRÙNG LỖI XUẤT FILE (`__repeat_of_earlier_row == True`: {entry['repeat_count']} dòng)**: "
                f"Theo Rulebook §8, khi tính tổng doanh thu / số lượng / xếp hạng trên bảng này PHẢI lọc bỏ dòng trùng (`~__repeat_of_earlier_row` hoặc `WHERE NOT \"__repeat_of_earlier_row\"`)."
            )
        if entry["continuation_count"] > 0:
            filled = ", ".join(f"`{c['name']}`" for c in entry["columns"] if c["name"].endswith("__filled"))
            lines.append(
                f"- **{entry['continuation_count']} dòng tiếp nối (`__continuation_line`) — bắt buộc dùng {filled}** "
                "khi lọc, nối hoặc nhóm theo thông tin đơn (§8). Lọc cột gốc có NULL sẽ mất dòng. "
                "Giữ nguyên số lượng, đơn giá và đơn vị từng dòng."
            )
        for trap in entry["traps"]:
            lines.append(f"- **{trap}**")
        lines.append("- Danh sách cột đầy đủ:")
        for c in entry["columns"]:
            role = c.get("role", "normal")
            if role == "date_iso":
                span = f", khoảng `{c['min_val']}`..`{c['max_val']}`" if c.get("min_val") else ""
                lines.append(
                    f"  - `{c['name']}` (`ISO YYYY-MM-DD`{span}, null={c['null_pct']}%) — "
                    f"**dùng `{c.get('filter_col', c['name'])}`, KHÔNG parse `{c['name']}__raw`**"
                )
            elif role == "date_raw":
                lines.append(
                    f"  - `{c['name']}` (`raw text`, null={c['null_pct']}%) — *chỉ đối chiếu gốc, KHÔNG dùng lọc ngày*"
                )
            elif role == "numeric_raw":
                lines.append(
                    f"  - `{c['name']}` (`raw text`, null={c['null_pct']}%) — *dùng cột số sạch `{c['name']}__number`*"
                )
            elif role == "numeric_clean":
                lines.append(
                    f"  - `{c['name']}` (`{c['dtype']}`, null={c['null_pct']}%) — **cột số sạch**"
                )
            else:
                lines.append(f"  - `{c['name']}` (`{c['dtype']}`, null={c['null_pct']}%)")
        if entry["categoricals"]:
            lines.append("- Giá trị phân biệt (cột text ít giá trị, đã lọc PII):")
            for col_name, dist_items in entry["categoricals"].items():
                formatted = ", ".join(f"{val!r} ({cnt})" for val, cnt in dist_items)
                lines.append(f"  - `{col_name}`: {formatted}")
        lines.append("")

    if excluded_entries:
        lines.append("## Bảng dòng loại trừ (`__excluded` — tiêu đề lặp, chân trang, dòng tổng cộng)")
        for ex in excluded_entries:
            reasons_txt = ", ".join(f"{k}: {v}" for k, v in ex["reasons"].items())
            lines.append(f"- `{ex['name']}` (`{ex['file']}`, **{ex['rows']}** dòng) — lý do: {reasons_txt}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def preprocess_business(biz_dir: Path, out_dir: Path) -> PreprocessReport:
    """Convert all clean files of a business directory into lossless Parquets + catalog.md."""
    biz_dir = Path(biz_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    business_id = biz_dir.name

    warnings: List[str] = []
    raw_tables: List[Tuple[str, pd.DataFrame]] = []

    files = list_business_files(biz_dir, include_readme=False)
    for fpath in files:
        ext = fpath.suffix.lower()
        try:
            if ext in {".xlsx", ".xls"}:
                for sname, df in _read_excel_sheets(fpath, warnings):
                    raw_tables.append((f"{fpath.stem}__{sname}", df))
            elif ext == ".csv":
                df = _read_csv_table(fpath, warnings)
                if df is not None and not df.empty:
                    raw_tables.append((fpath.stem, df))
            elif ext in {".sqlite", ".db"}:
                for tname, df in _read_sqlite_tables(fpath, warnings):
                    raw_tables.append((tname, df))
        except Exception as exc:
            warnings.append(f"{fpath.name}: lỗi không mong muốn khi đọc file ({exc})")

    # Group raw tables with identical data column signature (union across monthly sheets/files)
    grouped: Dict[Tuple[str, ...], List[Tuple[str, pd.DataFrame]]] = defaultdict(list)
    meta_cols = {"__source_file", "__source_sheet", "__source_row"}
    for label, df in raw_tables:
        data_cols = tuple(c for c in df.columns if c not in meta_cols)
        grouped[data_cols].append((label, df))

    used_names: set[str] = set()
    table_entries: List[Dict[str, Any]] = []
    excluded_entries: List[Dict[str, Any]] = []
    tables_by_name: Dict[str, Tuple[pd.DataFrame, List[str]]] = {}

    for data_cols_tuple, items in grouped.items():
        data_cols = list(data_cols_tuple)
        # Pick representative clean table name
        raw_name = items[0][0].split("__")[0] if len(items) > 1 else items[0][0]
        base_slug = _slugify(raw_name)
        table_name = base_slug
        idx = 2
        while table_name in used_names:
            table_name = f"{base_slug}_{idx}"
            idx += 1
        used_names.add(table_name)

        clean_parts: List[pd.DataFrame] = []
        excl_parts: List[pd.DataFrame] = []
        sources: List[str] = []

        for _, part_df in items:
            sf = str(part_df["__source_file"].iloc[0])
            ss = str(part_df["__source_sheet"].iloc[0])
            sources.append(f"{sf}:{ss}" if ss != "csv" else sf)
            yr = _infer_year_from_names(sf, ss)
            d_cols = _detect_date_columns(part_df, data_cols, yr)
            n_cols = _detect_numeric_candidate_cols(part_df, data_cols, d_cols)
            c_df, e_df = _split_non_data_rows(part_df, data_cols, d_cols, n_cols, yr)
            if not c_df.empty:
                clean_parts.append(c_df)
            if not e_df.empty:
                excl_parts.append(e_df)

        combined = pd.concat(clean_parts, ignore_index=True) if clean_parts else pd.DataFrame(columns=list(items[0][1].columns))
        combined = _add_companion_columns(combined, data_cols, warnings)
        combined = _finalize_for_parquet(combined, warnings)

        pq_file = f"{table_name}.parquet"
        combined.to_parquet(out_dir / pq_file, index=False)
        tables_by_name[table_name] = (combined, data_cols)

        # Build catalog metadata for this table
        col_meta: List[Dict[str, Any]] = []
        categoricals: Dict[str, List[Tuple[str, int]]] = {}
        all_cols_set = set(combined.columns)
        for col in combined.columns:
            null_pct = round(float(combined[col].isna().mean()) * 100, 1) if len(combined) > 0 else 0.0
            meta_item: Dict[str, Any] = {"name": col, "dtype": str(combined[col].dtype), "null_pct": null_pct, "role": "normal"}
            if f"{col}__raw" in all_cols_set:
                meta_item["role"] = "date_iso"
                if f"{col}__filled" in all_cols_set:
                    meta_item["filter_col"] = f"{col}__filled"
                valid_dates = [str(v) for v in combined[col].dropna().tolist() if str(v).strip()]
                if valid_dates:
                    meta_item["min_val"] = min(valid_dates)
                    meta_item["max_val"] = max(valid_dates)
            elif col.endswith("__raw"):
                meta_item["role"] = "date_raw"
            elif f"{col}__number" in all_cols_set:
                meta_item["role"] = "numeric_raw"
            elif col.endswith("__number"):
                meta_item["role"] = "numeric_clean"
            col_meta.append(meta_item)
            if (
                col in data_cols
                and not is_pii_column_name(col)
                and not col.endswith("__raw")
                and f"{col}__raw" not in all_cols_set
                and f"{col}__number" not in all_cols_set
                and not pd.api.types.is_numeric_dtype(combined[col])
                and not pd.api.types.is_bool_dtype(combined[col])
            ):
                vals = [_cell_str(v) for v in combined[col].tolist() if not _is_blank(v)]
                if len(vals) >= 4:
                    cnt = Counter(vals)
                    if 2 <= len(cnt) <= 25 and max(len(k) for k in cnt) <= 60:
                        categoricals[col] = cnt.most_common(25)

        repeat_count = int(_coerce_bool_series(combined["__repeat_of_earlier_row"]).sum()) if len(combined) > 0 else 0
        cont_count = int(_coerce_bool_series(combined["__continuation_line"]).sum()) if len(combined) > 0 else 0
        traps = _detect_structural_traps(combined, data_cols) if len(combined) > 0 else []

        table_entries.append(
            {
                "name": table_name,
                "file": pq_file,
                "rows": int(len(combined)),
                "sources": sources,
                "columns": col_meta,
                "categoricals": categoricals,
                "repeat_count": repeat_count,
                "continuation_count": cont_count,
                "traps": traps,
            }
        )

        if excl_parts:
            excl_combined = pd.concat(excl_parts, ignore_index=True)
            excl_combined = _finalize_for_parquet(excl_combined, warnings)
            ex_name = f"{table_name}__excluded"
            ex_file = f"{ex_name}.parquet"
            excl_combined.to_parquet(out_dir / ex_file, index=False)
            reason_counts = dict(Counter(str(x) for x in excl_combined["__exclude_reason"].tolist()))
            excluded_entries.append(
                {
                    "name": ex_name,
                    "file": ex_file,
                    "rows": int(len(excl_combined)),
                    "reasons": reason_counts,
                }
            )

    cross_table_notes = _detect_cross_table_traps(tables_by_name)
    catalog_md = _format_catalog_md(business_id, table_entries, excluded_entries, warnings, cross_table_notes=cross_table_notes)
    catalog_path = out_dir / "catalog.md"
    catalog_path.write_text(catalog_md, encoding="utf-8")

    manifest_path = out_dir / "manifest.json"
    manifest_payload = {
        "business_id": business_id,
        "tables": [{k: v for k, v in t.items() if k != "categoricals"} for t in table_entries],
        "excluded_tables": excluded_entries,
        "warnings": warnings,
    }
    manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return PreprocessReport(
        business_id=business_id,
        tables=table_entries,
        excluded_tables=excluded_entries,
        warnings=warnings,
        catalog_path=catalog_path,
        manifest_path=manifest_path,
    )
