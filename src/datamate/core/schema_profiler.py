"""Schema profiler: CSV, XLSX (multi-sheet / merged 2-row header) and SQLite -> compact, PII-safe Schema Card.

Design rules (plan v2):
* NEVER truncate the list of files / tables / sheets / columns inside the card; shrink samples and unique
  values first, and only truncate README text.
* Top-15 categorical unique values are exported only for safe low-cardinality columns (never PII / IDs /
  free text / numbers / dates).
* Works in Zero-README mode (user-uploaded files without README.md).
* Pure stdlib (openpyxl is used only when installed).
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .hygiene import is_pii_column_name, list_business_files, normalize_col_name
from .vn_utils import parse_vn_number

_NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

SCAN_ROWS = 5000  # rows scanned per table/sheet to find categorical values
MAX_COLS = 40
MAX_CATEGORICAL_UNIQUE = 25
TOP_K_UNIQUE = 15
MAX_SHEETS_FULL_PREVIEW = 6

_MONTH_SHEET_RE = re.compile(r"(?:t|thang|tháng)\s*\d+", re.I)
_PHONE_RE = re.compile(r"^(?:\+?84|0)\d{8,10}$")
_NUMLIKE_RE = re.compile(r"^[+-]?\(?\d[\d.,\s]*\)?\s*(?:k|tr|triệu|đ|vnđ|vnd|%)?$", re.I)
_DATELIKE_RE = re.compile(
    r"^(?:\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}(?:[T\s].*)?|\d{1,2}\s*(?:thg|tháng)\s*\d{1,2}.*|\d{1,2}:\d{2}.*)$",
    re.I,
)
_EXCEL_SERIAL_RE = re.compile(r"^\d{5}(?:\.\d+)?$")
_CODE_ID_RE = re.compile(r"^(?:ORD|PN|KH|SP|PAY|NCC|NV)\d+$")
_DATE_NAME_PARTS = ("ngay", "date", "thoigian", "hansudung", "hsd", "sinhnhat", "giolap", "taoluc")
_BLOCK_NAMES = frozenset({"id", "stt", "sothutu", "idcuahang", "ghichu", "diengiai", "note", "mota", "ghichukh"})

_VN_THG_HINT_RE = re.compile(r"^\s*(?:(?:ngày|ngay)\s+)?\d{1,2}\s*(?:thg|tháng|thang)\s*\d{1,2}\s*(?:năm|nam)?\s*\d{4}\s*$", re.I)
_VN_DMY_HINT_RE = re.compile(r"^\s*\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}(?:\s+.*)?$")
_VN_DM_HINT_RE = re.compile(r"^\s*\d{1,2}[/.-]\d{1,2}\s*$")
_VN_EXCEL_SERIAL_HINT_RE = re.compile(r"^[3-6]\d{4}(?:\.\d+)?$")
_MESSY_NUM_HINT_RE = re.compile(
    r"^\s*(?:"
    r"[+-]?\(?\d[\d.,\s]*(?:triệu|trieu|tr|k|vnđ|vnd|đ|d)\d*[\d.,\s]*(?:vnđ|vnd|đ|d)?\)?"
    r"|[+-]?\(\d[\d.,\s]*\)"
    r"|[+-]?\d{1,3}(?:[.\s]\d{3})+"
    r"|[+-]?\d{1,3}(?:,\d{3})+"
    r"|[+-]?\d+,\d{1,2}"
    r")\s*$",
    re.I,
)
_QTY_UNIT_STRICT_RE = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s+([a-zA-ZÀ-ỹ][^\s]*.*)$")
_QTY_UNIT_ANY_RE = re.compile(r"^\s*[+-]?\d+(?:[.,]\d+)?\s*(.*)$")
_NON_UNIT_WORDS = frozenset({"k", "tr", "triệu", "trieu", "đ", "vnđ", "vnd", "d", "thg", "tháng", "thang", "năm", "nam"})


# --------------------------------------------------------------------------------------
# Categorical / PII helpers
# --------------------------------------------------------------------------------------
def _looks_like_pii_value(v: str) -> bool:
    s = v.strip()
    return "@" in s or bool(_PHONE_RE.match(s.replace(" ", "").replace(".", "")))


def _is_safe_categorical_column(col_name: str, values: List[str]) -> bool:
    """True if a column is a low-cardinality, non-PII, non-ID, non-numeric, non-date text column."""
    name = str(col_name).strip()
    if not name or is_pii_column_name(name):
        return False
    norm = normalize_col_name(name)
    if norm in _BLOCK_NAMES or any(part in norm for part in _DATE_NAME_PARTS):
        return False
    vals = [str(v).strip() for v in values if v is not None and str(v).strip() != ""]
    if len(vals) < 6:
        return False
    if any(_looks_like_pii_value(v) for v in vals):
        return False
    if max(len(v) for v in vals) > 50:
        return False
    uniq = set(vals)
    if not (2 <= len(uniq) <= MAX_CATEGORICAL_UNIQUE):
        return False
    if len(uniq) / len(vals) > 0.5:
        return False
    numlike = sum(1 for v in vals if _NUMLIKE_RE.match(v) or _DATELIKE_RE.match(v))
    return numlike / len(vals) <= 0.7


def _detect_format_hints(columns: List[str], rows: List[List[str]]) -> Dict[str, Any]:
    """Detect messy VN date/number/qty columns and structural table traps on scanned rows."""
    scan = rows[:2000]
    if not columns or not scan:
        return {}

    date_cols: Dict[str, List[str]] = {}
    num_cols: Dict[str, List[str]] = {}
    qty_cols: Dict[str, List[str]] = {}

    for ci, col in enumerate(columns):
        name = str(col).strip()
        if not name or is_pii_column_name(name):
            continue
        norm = normalize_col_name(name)
        if norm in _BLOCK_NAMES:
            continue

        vals = [str(r[ci]).strip() for r in scan if ci < len(r) and r[ci] is not None and str(r[ci]).strip() != ""]
        if not vals:
            continue
        sample_vals = vals[:500]
        is_date_col = any(part in norm for part in _DATE_NAME_PARTS)

        # 1. Messy / mixed VN date check
        date_samples: List[str] = []
        date_hits = 0
        for v in sample_vals:
            if _VN_THG_HINT_RE.match(v) or _VN_DMY_HINT_RE.match(v) or _VN_DM_HINT_RE.match(v) or (
                is_date_col and _VN_EXCEL_SERIAL_HINT_RE.match(v)
            ):
                date_hits += 1
                s_short = v[:22]
                if s_short not in date_samples and len(date_samples) < 2:
                    date_samples.append(s_short)
        if date_hits > 0 and (
            (is_date_col and (date_hits >= 2 or date_hits / len(sample_vals) >= 0.05))
            or (not is_date_col and date_hits / len(sample_vals) >= 0.7)
        ):
            date_cols[name] = date_samples
            continue

        if is_date_col:
            continue

        # 2. Messy VN number/money check
        messy_samples: List[str] = []
        messy_hits = 0
        for v in sample_vals:
            if _MESSY_NUM_HINT_RE.match(v):
                messy_hits += 1
                s_short = v[:22]
                if s_short not in messy_samples and len(messy_samples) < 2:
                    messy_samples.append(s_short)
        if messy_hits >= 3 or (len(sample_vals) > 0 and messy_hits >= 2 and messy_hits / len(sample_vals) >= 0.01):
            parseable = sum(1 for v in sample_vals if parse_vn_number(v) is not None)
            if parseable / len(sample_vals) >= 0.7:
                num_cols[name] = messy_samples
                continue

        # 3. Quantity + trailing unit check (e.g. "2 xe 4m3", "3 chai")
        qty_samples: List[str] = []
        qty_hits = 0
        for v in sample_vals:
            m_q = _QTY_UNIT_STRICT_RE.match(v)
            if m_q and not _MESSY_NUM_HINT_RE.match(v):
                unit_head = m_q.group(2).strip().split()[0].lower()
                if unit_head not in _NON_UNIT_WORDS:
                    qty_hits += 1
                    s_short = v[:22]
                    if s_short not in qty_samples and len(qty_samples) < 1:
                        qty_samples.append(s_short)
        if qty_hits >= 3:
            any_qty = sum(1 for v in sample_vals if _QTY_UNIT_ANY_RE.match(v))
            if any_qty / len(sample_vals) >= 0.7:
                qty_cols[name] = qty_samples

    # Structural traps
    has_exact_dups = False
    if len(rows) >= 20:
        row_tuples = [tuple(str(c).strip() for c in r) for r in rows]
        if len(row_tuples) - len(set(row_tuples)) >= 2:
            has_exact_dups = True

    stripped_cols = [str(c).strip() for c in columns]
    has_repeated_header = any([str(c).strip() for c in r[: len(stripped_cols)]] == stripped_cols for r in scan[1:])

    has_blank_inherited = False
    if len(scan) >= 5 and len(columns) >= 3:
        col0_norm = normalize_col_name(columns[0])
        if col0_norm.startswith(("ma", "so", "hd", "ngay", "date", "don")):
            blank_rows = sum(
                1
                for r in scan[:500]
                if len(r) > 1 and not str(r[0]).strip() and sum(1 for c in r[1:] if str(c).strip()) >= 2
            )
            if blank_rows >= 2:
                has_blank_inherited = True

    hints: Dict[str, Any] = {}
    if date_cols:
        hints["date_vn"] = date_cols
    if num_cols:
        hints["number_vn"] = num_cols
    if qty_cols:
        hints["qty_unit"] = qty_cols
    if has_exact_dups:
        hints["has_exact_dups"] = True
    if has_repeated_header:
        hints["has_repeated_header"] = True
    if has_blank_inherited:
        hints["has_blank_inherited"] = True
    return hints


def _categorical_uniques(columns: List[str], rows: List[List[str]], top_k: int = TOP_K_UNIQUE) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for ci, col in enumerate(columns):
        name = str(col).strip()
        if not name or name in out:
            continue
        vals = [r[ci].strip() for r in rows if ci < len(r) and r[ci] is not None and str(r[ci]).strip() != ""]
        if _is_safe_categorical_column(name, vals):
            counter = Counter(vals)
            ordered = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            out[name] = [k for k, _ in ordered]
    return out


def _cell(v: Any, limit: int = 30) -> str:
    s = "" if v is None else str(v)
    s = s.replace("\n", " ").replace("\r", " ")
    return s[:limit]


def _mask_row(columns: List[str], row: List[str], limit: int = 30) -> List[str]:
    masked: List[str] = []
    for i, v in enumerate(row):
        col = columns[i] if i < len(columns) else ""
        if is_pii_column_name(col) or _looks_like_pii_value(str(v or "")):
            masked.append("<PII>" if str(v or "").strip() else "")
        else:
            masked.append(_cell(v, limit))
    return masked


def _col_letters_to_idx(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return max(0, idx - 1)


# --------------------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------------------
def _read_csv_preview(path: Path, max_rows: int = 3, scan_rows: int = SCAN_ROWS) -> Dict[str, Any]:
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                reader = csv.reader(f)
                header: List[str] = []
                scan: List[List[str]] = []
                total_rows = 0
                for row in reader:
                    if not any(str(c).strip() for c in row):
                        continue
                    if not header:
                        header = [str(c).strip() for c in row[:MAX_COLS]]
                        continue
                    total_rows += 1
                    if len(scan) < scan_rows:
                        scan.append([str(c) for c in row[:MAX_COLS]])
            return {
                "kind": "csv",
                "file": path.name,
                "size_kb": round(path.stat().st_size / 1024, 1),
                "encoding": enc,
                "num_rows": total_rows,
                "columns": header,
                "sample_rows": [_mask_row(header, r) for r in scan[:max_rows]],
                "categorical_uniques": _categorical_uniques(header, scan),
                "format_hints": _detect_format_hints(header, scan),
            }
        except UnicodeDecodeError:
            continue
    return {"kind": "csv", "file": path.name, "error": "decode_failed"}


# --------------------------------------------------------------------------------------
# SQLite
# --------------------------------------------------------------------------------------
def _read_sqlite_preview(path: Path, max_rows: int = 2, scan_rows: int = SCAN_ROWS) -> Dict[str, Any]:
    con = sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro", uri=True)
    try:
        tables_info: List[Dict[str, Any]] = []
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
        for t in tables:
            cnt = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")').fetchall()]
            scan_raw = con.execute(f'SELECT * FROM "{t}" LIMIT {int(scan_rows)}').fetchall()
            scan = [["" if v is None else str(v) for v in r[:MAX_COLS]] for r in scan_raw]
            tables_info.append(
                {
                    "table": t,
                    "num_rows": cnt,
                    "columns": cols[:MAX_COLS],
                    "sample_rows": [_mask_row(cols, r) for r in scan[:max_rows]],
                    "categorical_uniques": _categorical_uniques(cols[:MAX_COLS], scan),
                    "format_hints": _detect_format_hints(cols[:MAX_COLS], scan),
                }
            )
        return {
            "kind": "sqlite",
            "file": path.name,
            "size_kb": round(path.stat().st_size / 1024, 1),
            "tables": tables_info,
        }
    finally:
        con.close()


# --------------------------------------------------------------------------------------
# XLSX
# --------------------------------------------------------------------------------------
def _select_sheet_indices(sheet_names: List[str]) -> List[int]:
    n = len(sheet_names)
    if n <= MAX_SHEETS_FULL_PREVIEW:
        return list(range(n))
    picks = [0]
    non_month = [i for i, nm in enumerate(sheet_names) if i > 0 and not _MONTH_SHEET_RE.search(nm)]
    picks.extend(non_month[:4])
    if n - 1 not in picks:
        picks.append(n - 1)
    return sorted(set(picks))


def _nonblank(row: List[str]) -> int:
    return sum(1 for v in row if str(v).strip() != "")


def _mostly_numeric(row: List[str]) -> bool:
    vals = [str(v).strip() for v in row if str(v).strip() != ""]
    if not vals:
        return False
    return sum(1 for v in vals if _NUMLIKE_RE.match(v)) / len(vals) > 0.6


def _detect_header_indexed(indexed_rows: List[Tuple[int, List[str]]]) -> Tuple[int, int, bool, List[str]]:
    """Return (pos_in_list, excel_0based_row_index, merged_header_detected, group_labels)."""
    if not indexed_rows:
        return 0, 0, False, []

    cand = indexed_rows[:6]
    widths = [_nonblank(r) for _, r in cand]
    max_w = max(widths)

    chosen_pos = 0
    chosen_excel_idx = cand[0][0]
    chosen_cells = cand[0][1]

    for pos, (ridx, cells) in enumerate(cand):
        vals = [str(c).strip() for c in cells if str(c).strip()]
        w = len(vals)
        if max_w >= 2 and w < max(2, int(0.6 * max_w)):
            continue
        n_data = sum(
            1
            for v in vals
            if _NUMLIKE_RE.match(v)
            or _DATELIKE_RE.match(v)
            or _EXCEL_SERIAL_RE.match(v)
            or _CODE_ID_RE.match(v)
        )
        if w > 0 and n_data / w > 0.35:
            continue
        if w <= 2 and any(":" in v for v in vals) and max_w >= 3:
            continue
        chosen_pos = pos
        chosen_excel_idx = ridx
        chosen_cells = cells
        break

    merged = False
    group_labels: List[str] = []
    if chosen_pos > 0:
        prev_ridx, prev_cells = cand[chosen_pos - 1]
        if prev_ridx == chosen_excel_idx - 1:
            prev_vals = [str(c).strip() for c in prev_cells if str(c).strip()]
            if 1 <= len(prev_vals) < _nonblank(chosen_cells):
                merged = True
                group_labels = prev_vals

    return chosen_pos, chosen_excel_idx, merged, group_labels


def _analyze_sheet_rows(sheet: str, indexed_rows: List[Tuple[int, List[str]]]) -> Dict[str, Any]:
    pos, header_excel_idx, merged, group_row = _detect_header_indexed(indexed_rows)
    columns: List[str] = []
    if indexed_rows:
        columns = [str(c).strip() for c in indexed_rows[pos][1]][:MAX_COLS]
        while columns and columns[-1] == "":
            columns.pop()
    data_rows = [r for _, r in indexed_rows[pos + 1 :]]
    raw_rows = [r for _, r in indexed_rows[:4]]
    return {
        "sheet": sheet,
        "header_row_index": header_excel_idx,
        "merged_header_detected": merged,
        "group_labels": group_row,
        "columns": columns,
        "sample_rows": [_mask_row(columns, r) for r in data_rows[:2]],
        "categorical_uniques": _categorical_uniques(columns, data_rows),
        "format_hints": _detect_format_hints(columns, data_rows),
        "top_rows": [[_cell(v, 50) for v in r[:25]] for r in raw_rows],
    }


def _xlsx_iter_rows_openpyxl(ws: Any, limit: int) -> Iterator[Tuple[int, List[str]]]:
    count = 0
    for raw_idx, row in enumerate(ws.iter_rows(values_only=True)):
        vals: List[str] = []
        for v in row[:MAX_COLS]:
            if v is None:
                vals.append("")
            elif hasattr(v, "isoformat"):
                try:
                    vals.append(v.isoformat(sep=" "))
                except TypeError:
                    vals.append(v.isoformat())
            else:
                vals.append(str(v))
        while vals and vals[-1] == "":
            vals.pop()
        if vals and any(x.strip() for x in vals):
            yield raw_idx, vals
            count += 1
            if count >= limit:
                break


def _xlsx_preview_openpyxl(path: Path, max_preview_rows: int = 4, scan_rows: int = SCAN_ROWS) -> Dict[str, Any]:
    import openpyxl  # type: ignore

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        sheet_names = list(wb.sheetnames)
        previews = []
        for idx in _select_sheet_indices(sheet_names):
            rows = list(_xlsx_iter_rows_openpyxl(wb[sheet_names[idx]], scan_rows))
            previews.append(_analyze_sheet_rows(sheet_names[idx], rows))
        return {
            "kind": "xlsx",
            "file": path.name,
            "size_kb": round(path.stat().st_size / 1024, 1),
            "sheets": sheet_names,
            "previews": previews,
        }
    finally:
        wb.close()


def _xlsx_preview_stdlib(path: Path, max_preview_rows: int = 4, scan_rows: int = SCAN_ROWS) -> Dict[str, Any]:
    """Fast stdlib fallback using zipfile + iterparse (never loads a full sheet XML)."""
    with zipfile.ZipFile(path) as z:
        wb_root = ET.fromstring(z.read("xl/workbook.xml"))
        ns = {"m": _NS_MAIN}
        sheet_els = wb_root.findall(".//m:sheet", ns)
        sheet_names = [el.attrib["name"] for el in sheet_els]
        rid_list = [el.attrib.get(f"{{{_NS_REL}}}id", "") for el in sheet_els]

        rels_map: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in z.namelist():
            rels_root = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root:
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "").lstrip("/")
                if target and not target.startswith("xl/"):
                    target = f"xl/{target}"
                rels_map[rid] = target

        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            with z.open("xl/sharedStrings.xml") as sf:
                for _event, elem in ET.iterparse(sf, events=("end",)):
                    if elem.tag == f"{{{_NS_MAIN}}}si":
                        txt = "".join(t.text or "" for t in elem.iter(f"{{{_NS_MAIN}}}t"))
                        shared_strings.append(txt[:80])
                        elem.clear()

        row_tag = f"{{{_NS_MAIN}}}row"
        cell_tag = f"{{{_NS_MAIN}}}c"
        val_tag = f"{{{_NS_MAIN}}}v"
        is_tag = f"{{{_NS_MAIN}}}is"
        t_tag = f"{{{_NS_MAIN}}}t"

        previews: List[Dict[str, Any]] = []
        for idx in _select_sheet_indices(sheet_names):
            target = rels_map.get(rid_list[idx], "")
            rows: List[Tuple[int, List[str]]] = []
            seq_idx = 0
            if target and target in z.namelist():
                with z.open(target) as shf:
                    for _event, elem in ET.iterparse(shf, events=("end",)):
                        if elem.tag != row_tag:
                            continue
                        r_attr = elem.attrib.get("r", "")
                        try:
                            excel_idx = int(r_attr) - 1 if r_attr else seq_idx
                        except ValueError:
                            excel_idx = seq_idx
                        seq_idx = max(seq_idx + 1, excel_idx + 1)

                        row_vals: Dict[int, str] = {}
                        for c in elem.findall(cell_tag):
                            ref = c.attrib.get("r", "")
                            col_i = _col_letters_to_idx(ref) if ref else len(row_vals)
                            ctype = c.attrib.get("t", "")
                            val = ""
                            if ctype == "s":
                                v_el = c.find(val_tag)
                                if v_el is not None and v_el.text is not None:
                                    si = int(v_el.text)
                                    val = shared_strings[si] if si < len(shared_strings) else ""
                            elif ctype == "inlineStr":
                                is_el = c.find(is_tag)
                                if is_el is not None:
                                    val = "".join(t.text or "" for t in is_el.iter(t_tag))
                            else:
                                v_el = c.find(val_tag)
                                if v_el is not None and v_el.text is not None:
                                    val = v_el.text
                            if col_i < MAX_COLS:
                                row_vals[col_i] = val[:80]
                        if row_vals:
                            max_c = max(row_vals.keys())
                            row_list = [row_vals.get(i, "") for i in range(max_c + 1)]
                            if any(v.strip() for v in row_list):
                                rows.append((excel_idx, row_list))
                        elem.clear()
                        if len(rows) >= scan_rows:
                            break
            previews.append(_analyze_sheet_rows(sheet_names[idx], rows))

        return {
            "kind": "xlsx",
            "file": path.name,
            "size_kb": round(path.stat().st_size / 1024, 1),
            "sheets": sheet_names,
            "previews": previews,
        }


# --------------------------------------------------------------------------------------
# Business profile
# --------------------------------------------------------------------------------------
def profile_business(biz_dir: Path) -> Dict[str, Any]:
    """Build a structured schema profile for one business (or one user-upload) directory."""
    biz_dir = Path(biz_dir)
    readme_path = biz_dir / "README.md"
    readme_text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

    files_info: List[Dict[str, Any]] = []
    for f in list_business_files(biz_dir, include_readme=False):
        ext = f.suffix.lower()
        try:
            if ext == ".csv":
                files_info.append(_read_csv_preview(f))
            elif ext in {".sqlite", ".sqlite3", ".db"}:
                files_info.append(_read_sqlite_preview(f))
            elif ext in {".xlsx", ".xlsm"}:
                try:
                    files_info.append(_xlsx_preview_openpyxl(f))
                except ImportError:
                    files_info.append(_xlsx_preview_stdlib(f))
            else:
                files_info.append({"kind": ext.lstrip(".") or "other", "file": f.name, "size_kb": round(f.stat().st_size / 1024, 1)})
        except Exception as exc:  # keep profiling the rest of the shop
            files_info.append({"kind": ext.lstrip(".") or "other", "file": f.name, "error": f"{type(exc).__name__}: {exc}"[:160]})

    return {
        "business_id": biz_dir.name,
        "readme": readme_text,
        "clean_files": [fi["file"] for fi in files_info],
        "files": files_info,
    }


def _group_split_files(files_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collapse numbered/monthly split files (e.g. BanHang_T1..T12) into compact groups."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for fi in files_info:
        name = fi["file"]
        stem = Path(name).stem
        sig = re.sub(r"(?:_T\d{1,2}_\d{4}|_Thang\d{2}_\d{4}|_\d{4}|_\d+)$", "_*", stem) + Path(name).suffix
        if sig not in groups:
            groups[sig] = []
            order.append(sig)
        groups[sig].append(fi)

    out: List[Dict[str, Any]] = []
    for sig in order:
        items = groups[sig]
        out.append({"representative": items[0], "all_files": [it["file"] for it in items], "items": items})
    return out


# --------------------------------------------------------------------------------------
# Schema Card rendering
# --------------------------------------------------------------------------------------
def _fmt_uniques(uniq: Dict[str, List[str]], top: Optional[int]) -> Optional[str]:
    if not uniq or top is None or top <= 0:
        return None
    parts = [f"{col}={vals[:top]}" for col, vals in uniq.items()]
    return "giá trị phân loại: " + "; ".join(parts)


def _merge_format_hints(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    for key in ("date_vn", "number_vn", "qty_unit"):
        if key in src:
            bucket = dst.setdefault(key, {})
            for col, exs in src[key].items():
                bucket.setdefault(col, exs)
    for flag in ("has_exact_dups", "has_repeated_header", "has_blank_inherited"):
        if src.get(flag):
            dst[flag] = True


def _fmt_hints(hints: Optional[Dict[str, Any]], is_sqlite: bool = False) -> Optional[str]:
    if not hints:
        return None
    parts: List[str] = []
    if hints.get("date_vn"):
        cols_s = ", ".join(f"{c} ({exs[0]!r})" if exs else c for c, exs in list(hints["date_vn"].items())[:4])
        parts.append(f"ngày cần parse_vn_date: {cols_s}")
    if hints.get("number_vn"):
        cols_s = ", ".join(f"{c} ({exs[0]!r})" if exs else c for c, exs in list(hints["number_vn"].items())[:4])
        parts.append(f"số/tiền cần parse_vn_number: {cols_s}")
    if hints.get("qty_unit"):
        cols_s = ", ".join(f"{c} ({exs[0]!r})" if exs else c for c, exs in list(hints["qty_unit"].items())[:3])
        parts.append(f"SL+đơn vị cần parse_qty_and_unit: {cols_s}")
    if hints.get("has_exact_dups"):
        parts.append("có dòng trùng nguyên dòng (Rulebook §8: kiểm tra drop_duplicates theo mã đơn)")
    if hints.get("has_repeated_header"):
        parts.append("có dòng lặp lại tiêu đề cột (cần lọc bỏ)")
    if hints.get("has_blank_inherited"):
        parts.append("có ô đầu dòng trống kế thừa từ dòng trên (Rulebook §8)")
    if not parts:
        return None
    suffix = " [SQLite: KHÔNG so sánh/SUM SQL thô; dùng UDF parse_vn_date/parse_vn_number hoặc Python]" if (is_sqlite and (hints.get("date_vn") or hints.get("number_vn"))) else ""
    return "lưu ý dữ liệu: " + "; ".join(parts) + suffix


def _fmt_sheet_list(sheets: List[str], max_show: int = 8) -> str:
    if len(sheets) <= max_show:
        return str(sheets)
    half = max_show // 2
    return str(sheets[:half] + ["..."] + sheets[-1:])


def _render_struct(files_info: List[Dict[str, Any]], samples: bool, top_unique: Optional[int]) -> str:
    lines: List[str] = []
    for grp in _group_split_files(files_info):
        rep = grp["representative"]
        all_names = grp["all_files"]
        items = grp.get("items", [rep])
        if len(all_names) == 1:
            header_label = rep["file"]
        else:
            more = ", ".join(all_names[1:4]) + ("..." if len(all_names) > 4 else "")
            header_label = f"{all_names[0]} (+{len(all_names) - 1} file cùng cấu trúc: {more})"
        kind = rep.get("kind")
        if rep.get("error"):
            lines.append(f"- **{header_label}** ({kind}, không đọc được: {rep['error']})")
        elif kind == "csv":
            lines.append(f"- **{header_label}** (CSV, {rep.get('num_rows', '?')} dòng): cột = `{rep.get('columns', [])}`")
            if samples and rep.get("sample_rows"):
                lines.append(f"  - mẫu 1: `{rep['sample_rows'][0]}`")
            u = _fmt_uniques(rep.get("categorical_uniques", {}), top_unique)
            if u:
                lines.append(f"  - {u}")
            fh = _fmt_hints(rep.get("format_hints"))
            if fh:
                lines.append(f"  - {fh}")
        elif kind == "sqlite":
            lines.append(f"- **{header_label}** (SQLite, {len(rep.get('tables', []))} bảng):")
            for t in rep.get("tables", []):
                lines.append(f"  - bảng `{t['table']}` ({t['num_rows']} dòng): `{t['columns']}`")
                if samples and t.get("sample_rows"):
                    lines.append(f"    - mẫu: `{t['sample_rows'][0]}`")
                u = _fmt_uniques(t.get("categorical_uniques", {}), top_unique)
                if u:
                    lines.append(f"    - {u}")
                fh = _fmt_hints(t.get("format_hints"), is_sqlite=True)
                if fh:
                    lines.append(f"    - {fh}")
        elif kind == "xlsx":
            if len(items) > 1 and len({tuple(it.get("sheets", [])) for it in items}) > 1:
                per_file = "; ".join(
                    f"{it['file']} ({len(it.get('sheets', []))} sheet: {_fmt_sheet_list(it.get('sheets', []), 6)})"
                    for it in items
                )
                lines.append(f"- **{header_label}** (XLSX, các file có sheet khác nhau: {per_file}):")
            else:
                sheets = rep.get("sheets", [])
                lines.append(f"- **{header_label}** (XLSX, {len(sheets)} sheet: {_fmt_sheet_list(sheets, 8)}):")
            # merge sheets with identical columns
            merged: List[Dict[str, Any]] = []
            by_cols: Dict[Tuple[str, ...], Dict[str, Any]] = {}
            for pv in rep.get("previews", []):
                key = tuple(pv.get("columns", []))
                if key in by_cols:
                    by_cols[key]["sheets"].append(pv["sheet"])
                    for ck, cv in pv.get("categorical_uniques", {}).items():
                        by_cols[key]["uniq"].setdefault(ck, cv)
                    _merge_format_hints(by_cols[key]["hints"], pv.get("format_hints") or {})
                else:
                    entry = {
                        "sheets": [pv["sheet"]],
                        "pv": pv,
                        "uniq": dict(pv.get("categorical_uniques", {})),
                        "hints": dict(pv.get("format_hints") or {}),
                    }
                    by_cols[key] = entry
                    merged.append(entry)
            for entry in merged:
                pv = entry["pv"]
                sh = ", ".join(f"`{s}`" for s in entry["sheets"])
                h_idx = int(pv.get("header_row_index", 0) or 0)
                hdr_note = ""
                if pv.get("merged_header_detected"):
                    hdr_note = f" [header gộp 2 dòng: nhóm {pv.get('group_labels', [])}; đọc bằng header={h_idx}]"
                elif h_idx > 0:
                    hdr_note = f" [header ở dòng {h_idx + 1} -> đọc bằng header={h_idx}]"
                lines.append(f"  - sheet {sh}{hdr_note}: cột = `{pv.get('columns', [])}`")
                if samples and pv.get("sample_rows"):
                    lines.append(f"    - mẫu 1: `{pv['sample_rows'][0]}`")
                u = _fmt_uniques(entry["uniq"], top_unique)
                if u:
                    lines.append(f"    - {u}")
                fh = _fmt_hints(entry["hints"])
                if fh:
                    lines.append(f"    - {fh}")
        else:
            lines.append(f"- **{header_label}** ({kind})")
    return "\n".join(lines)


def _compress_readme(readme: str) -> str:
    """Drop the redundant '## File' list, blank lines and bold markers from a business README."""
    out: List[str] = []
    skip = False
    for line in readme.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            skip = stripped.lower().lstrip("# ").strip() == "file"
            if skip:
                continue
        if skip or not stripped:
            continue
        out.append(line.rstrip().replace("**", ""))
    return "\n".join(out)


def _fit_readme(readme: str, budget: int) -> str:
    if len(readme) <= budget:
        return readme
    kept: List[str] = []
    used = 0
    for line in readme.splitlines():
        if used + len(line) + 1 > budget:
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept) + "\n...[README truncated]..."


def format_schema_card_md(profile: Dict[str, Any], max_chars: int = 7000) -> str:
    """Format a compact Markdown Schema Card for LLM prompts.

    Table / sheet / column lists are NEVER truncated. If the structure is too big, detail is dropped in this order:
    sample rows -> unique values top-15 -> top-8 -> none. README gets the remaining budget (min 1200 chars).
    """
    files_info = profile.get("files", [])
    readme = _compress_readme(profile.get("readme", "").strip()) if profile.get("readme", "").strip() else ""
    readme_need = min(len(readme), 1200)

    levels: List[Tuple[bool, Optional[int]]] = [(True, TOP_K_UNIQUE), (False, TOP_K_UNIQUE), (False, 8), (False, None)]
    struct_text = ""
    for samples, top in levels:
        struct_text = _render_struct(files_info, samples, top)
        if len(struct_text) + readme_need + 250 <= max_chars:
            break

    lines: List[str] = [f"### Business: {profile['business_id']}"]
    if readme:
        readme_budget = max(1200, max_chars - len(struct_text) - 250)
        lines.append("#### README nghiệp vụ:")
        lines.append(_fit_readme(readme, readme_budget))
    lines.append(f"#### Danh sách file sạch ({len(profile.get('clean_files', []))}): {', '.join(profile.get('clean_files', []))}")
    lines.append("#### Cấu trúc file & cột thực tế (đầy đủ, không cắt bảng/cột):")
    lines.append(struct_text)
    return "\n".join(lines)


def save_profile(profile: Dict[str, Any], out_dir: Path, max_chars: int = 7000) -> None:
    """Persist both JSON profile and Markdown Schema Card to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bid = profile["business_id"]
    (out_dir / f"{bid}.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"{bid}.md").write_text(format_schema_card_md(profile, max_chars=max_chars), encoding="utf-8")
