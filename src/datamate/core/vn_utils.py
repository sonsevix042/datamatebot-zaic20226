"""Utilities for messy Vietnamese business data, rounding, and lunar calendar lookup."""

from __future__ import annotations

import csv
import datetime as dt
import math
import re
import sqlite3
import unicodedata
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

_EXCEL_EPOCH = dt.date(1899, 12, 30)
_EXCEL_EPOCH_DT = dt.datetime(1899, 12, 30)
_THG_DATE_RE = re.compile(
    r"^\s*(?:(?:ngày|ngay)\s+)?(\d{1,2})\s*(?:thg|tháng|thang)\s*(\d{1,2})\s*(?:năm|nam)?\s*(\d{4})\s*$",
    re.I,
)
_DMY_FULL_RE = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})(?:\s+.*)?$")
_DM_SHORT_RE = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})\s*$")
_ISO_DATE_RE = re.compile(r"^\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:[T\s].*)?$")
_ISO_DT_RE = re.compile(r"^\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})[T\s](\d{1,2}):(\d{2})(?::(\d{2}))?.*$")
_DMY_DT_RE = re.compile(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})\s+(\d{1,2}):(\d{2})(?::(\d{2}))?.*$")
_QTY_UNIT_RE = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*(.*)$")


def normalize_vi_text(text: object) -> str:
    """Normalize Unicode to NFC and collapse repeated whitespace."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", s).strip()


def normalize_for_match(text: object) -> str:
    """Normalize Vietnamese string for matching per Rulebook §9.

    Case-insensitive, ignores whitespace and punctuation, while preserving Vietnamese
    diacritics.
    """
    s = unicodedata.normalize("NFC", str(text or "")).casefold()
    # Keep only letters and digits (Unicode-aware, preserves Vietnamese diacritics)
    return "".join(ch for ch in s if ch.isalnum())


def _unwrap_scalar(val: object) -> object:
    if hasattr(val, "item") and callable(val.item) and not isinstance(val, (bool, int, float, str, Decimal, dt.date, dt.datetime)):
        try:
            return val.item()
        except Exception:
            return val
    return val


def _to_decimal(val: object) -> Decimal:
    """Convert numeric or VN-formatted numeric values to a finite Decimal or raise ValueError."""
    val = _unwrap_scalar(val)
    if val is None or isinstance(val, bool):
        raise ValueError(f"Không thể làm tròn giá trị không phải số: {val!r}")
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise ValueError(f"Không thể làm tròn giá trị Decimal không hữu hạn: {val!r}")
        return val
    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            raise ValueError(f"Không thể làm tròn giá trị không hữu hạn (NaN/Inf): {val!r}")
        return Decimal(str(val))
    if isinstance(val, str):
        parsed = parse_vn_number(val)
        if parsed is not None:
            return Decimal(str(parsed))
        raise ValueError(
            f"Giá trị chuỗi không phải số (có thể cột chưa gọi parse_vn_number trước khi .sum()): {val[:80]!r}"
        )
    try:
        dec = Decimal(str(val).strip())
    except InvalidOperation as exc:
        raise ValueError(f"Không thể chuyển sang Decimal: {val!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Giá trị Decimal không hữu hạn: {val!r}")
    return dec


def round_half_up(val: Union[int, float, Decimal], ndigits: int = 2) -> float:
    """Round using standard half-up rounding (not Python banker's rounding)."""
    d = _to_decimal(val)
    quant = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    rounded = d.quantize(quant, rounding=ROUND_HALF_UP)
    return float(rounded)


def round_half_up_int(val: Union[int, float, Decimal]) -> int:
    """Round monetary values to nearest VND with 0.5 rounded up (Rulebook §3 & §9)."""
    d = _to_decimal(val)
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def parse_vn_number(val: object) -> Optional[Union[int, float]]:
    """Parse messy Vietnamese numeric strings into int or float.

    Supports formats observed in DataMate:
    - "79k", "79K", "79k5", "1,5tr", "1tr090", "1,156tr"
    - "50.000đ", "129 000", "560,000", "1.250.000 VNĐ"
    - "(15.000)" -> -15000
    - Decimal comma like "12,5" or "1,25"
    """
    val = _unwrap_scalar(val)
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return int(val) if val.is_integer() else val

    s = unicodedata.normalize("NFC", str(val)).strip()
    if not s or s.lower() in {"nan", "none", "null", "na", "n/a", "-", "--"}:
        return None

    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()
    if s.startswith("-"):
        negative = True
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()

    s_low = s.lower()
    # Strip currency suffixes first
    s_low = re.sub(r"(?:vnđ|vnd|đ|d)\s*$", "", s_low).strip()

    dec: Optional[Decimal] = None
    m_tr = re.fullmatch(r"(\d+)\s*(?:triệu|trieu|tr)\s*(\d+)", s_low)
    m_k = re.fullmatch(r"(\d+)\s*k\s*(\d+)", s_low)
    if m_tr:
        try:
            dec = Decimal(f"{m_tr.group(1)}.{m_tr.group(2)}") * Decimal(1_000_000)
        except InvalidOperation:
            return None
    elif m_k:
        try:
            dec = Decimal(f"{m_k.group(1)}.{m_k.group(2)}") * Decimal(1_000)
        except InvalidOperation:
            return None
    else:
        multiplier = 1
        if re.search(r"(?:triệu|trieu|tr)\s*$", s_low):
            multiplier = 1_000_000
            s_low = re.sub(r"(?:triệu|trieu|tr)\s*$", "", s_low).strip()
        elif s_low.endswith("k"):
            multiplier = 1_000
            s_low = s_low[:-1].strip()

        # Remove internal spaces used as thousand separators ("129 000")
        cleaned = s_low.replace(" ", "").replace("\u00a0", "")
        if not cleaned:
            return None

        # Disambiguate '.' and ','
        if "." in cleaned and "," in cleaned:
            last_dot = cleaned.rfind(".")
            last_comma = cleaned.rfind(",")
            if last_comma > last_dot:
                cleaned = cleaned.replace(".", "").replace(",", ".")
            else:
                cleaned = cleaned.replace(",", "")
        elif "." in cleaned:
            parts = cleaned.split(".")
            if multiplier > 1:
                if len(parts) > 2:
                    if not (parts[0].isdigit() and 1 <= len(parts[0]) <= 3 and all(p.isdigit() and len(p) == 3 for p in parts[1:])):
                        return None
                    cleaned = "".join(parts)
            elif len(parts) > 2:
                if not (parts[0].isdigit() and 1 <= len(parts[0]) <= 3 and all(p.isdigit() and len(p) == 3 for p in parts[1:])):
                    return None
                cleaned = "".join(parts)
            elif len(parts) == 2 and len(parts[1]) == 3 and parts[0].isdigit() and 1 <= len(parts[0]) <= 3:
                cleaned = "".join(parts)
        elif "," in cleaned:
            parts = cleaned.split(",")
            if multiplier > 1:
                if len(parts) > 2:
                    if not (parts[0].isdigit() and 1 <= len(parts[0]) <= 3 and all(p.isdigit() and len(p) == 3 for p in parts[1:])):
                        return None
                    cleaned = "".join(parts)
                else:
                    cleaned = cleaned.replace(",", ".")
            elif len(parts) > 2:
                if not (parts[0].isdigit() and 1 <= len(parts[0]) <= 3 and all(p.isdigit() and len(p) == 3 for p in parts[1:])):
                    return None
                cleaned = "".join(parts)
            elif len(parts) == 2 and len(parts[1]) == 3 and parts[0].isdigit() and 1 <= len(parts[0]) <= 3:
                cleaned = "".join(parts)
            else:
                cleaned = cleaned.replace(",", ".")

        if not re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
            return None

        try:
            dec = Decimal(cleaned) * Decimal(multiplier)
        except InvalidOperation:
            return None

    if negative:
        dec = -dec

    if dec == dec.to_integral_value():
        return int(dec)
    return float(dec)


def parse_vn_date(val: object, default_year: Optional[int] = None) -> Optional[str]:
    """Parse messy date representations into canonical 'YYYY-MM-DD' string.

    Handles ISO timestamps, dd/mm/yyyy, '1 thg 6 2025', dd/mm with default_year,
    and Excel serial numbers/timestamps (e.g., 45689 or '45689.25256944444' -> '2025-02-01').
    """
    if val is None or isinstance(val, bool) or type(val).__name__ == "NaTType":
        return None
    val = _unwrap_scalar(val)
    if val is None or isinstance(val, bool) or type(val).__name__ == "NaTType":
        return None
    if isinstance(val, dt.datetime):
        try:
            return val.date().isoformat()
        except (ValueError, TypeError):
            return None
    if isinstance(val, dt.date):
        try:
            return val.isoformat()
        except (ValueError, TypeError):
            return None

    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            return None
        serial = int(val)
        if 30000 <= serial <= 70000:
            return (_EXCEL_EPOCH + dt.timedelta(days=serial)).isoformat()
        return None

    s = normalize_vi_text(val)
    if not s or s.lower() in {"nan", "none", "null", "na", "n/a", "-", "--", "nat"}:
        return None

    # Excel serial encoded as string ("45689", "45689.0", or "45689.25256944444")
    if re.fullmatch(r"\d{5}(?:\.\d+)?", s):
        serial = int(float(s))
        if 30000 <= serial <= 70000:
            return (_EXCEL_EPOCH + dt.timedelta(days=serial)).isoformat()

    m = _ISO_DATE_RE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return dt.date(y, mo, d).isoformat()
        except ValueError:
            return None

    m = _THG_DATE_RE.match(s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return dt.date(y, mo, d).isoformat()
        except ValueError:
            return None

    m = _DMY_FULL_RE.match(s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        try:
            return dt.date(y, mo, d).isoformat()
        except ValueError:
            return None

    m = _DM_SHORT_RE.match(s)
    if m and default_year is not None:
        d, mo = int(m.group(1)), int(m.group(2))
        try:
            return dt.date(default_year, mo, d).isoformat()
        except ValueError:
            return None

    return None


def parse_vn_datetime(val: object, default_year: Optional[int] = None) -> Optional[str]:
    """Parse messy date/time values (including Excel float serials) into 'YYYY-MM-DD HH:MM:SS'."""
    if val is None or isinstance(val, bool) or type(val).__name__ == "NaTType":
        return None
    val = _unwrap_scalar(val)
    if val is None or isinstance(val, bool) or type(val).__name__ == "NaTType":
        return None
    if isinstance(val, dt.datetime):
        try:
            return val.strftime("%Y-%m-%d %H:%M:%S")
        except (ValueError, TypeError):
            return None
    if isinstance(val, dt.date):
        try:
            return f"{val.isoformat()} 00:00:00"
        except (ValueError, TypeError):
            return None

    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval):
            return None
        if 30000 <= fval <= 70000:
            days = int(fval)
            secs = round((fval - days) * 86400)
            return (_EXCEL_EPOCH_DT + dt.timedelta(days=days, seconds=secs)).strftime("%Y-%m-%d %H:%M:%S")
        return None

    s = normalize_vi_text(val)
    if not s or s.lower() in {"nan", "none", "null", "na", "n/a", "-", "--", "nat"}:
        return None

    if re.fullmatch(r"\d{5}(?:\.\d+)?", s):
        fval = float(s)
        if 30000 <= fval <= 70000:
            days = int(fval)
            secs = round((fval - days) * 86400)
            return (_EXCEL_EPOCH_DT + dt.timedelta(days=days, seconds=secs)).strftime("%Y-%m-%d %H:%M:%S")

    m = _ISO_DT_RE.match(s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)
        try:
            return dt.datetime(y, mo, d, hh, mm, ss).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None

    m = _DMY_DT_RE.match(s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        hh, mm, ss = int(m.group(4)), int(m.group(5)), int(m.group(6) or 0)
        try:
            return dt.datetime(y, mo, d, hh, mm, ss).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None

    d_iso = parse_vn_date(s, default_year=default_year)
    return f"{d_iso} 00:00:00" if d_iso else None


def parse_qty_and_unit(val: object) -> Tuple[Optional[float], Optional[str]]:
    """Split quantity and optional trailing unit (e.g. '2 xe 4m3' -> (2.0, 'xe 4m3'))."""
    if val is None or isinstance(val, bool):
        return None, None
    if isinstance(val, (int, float)):
        if val != val:
            return None, None
        return float(val), None

    s = normalize_vi_text(val)
    if not s:
        return None, None
    m = _QTY_UNIT_RE.match(s)
    if not m:
        return None, None
    qty = float(m.group(1).replace(",", "."))
    unit = m.group(2).strip() or None
    return qty, unit


def load_calendar(calendar_path: Path) -> List[Dict[str, str]]:
    """Load DataMate calendar.csv rows."""
    with Path(calendar_path).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_tet_range(calendar_path: Path, lunar_year: int) -> Tuple[str, str]:
    """Return (start_date, end_date) in ISO format for Lunar New Year `lunar_year`.

    Per Rulebook §2: Tet of lunar year Y runs from 23rd of lunar month 12 of (Y - 1)
    through the 10th of lunar month 1 of Y (inclusive).
    """
    rows = load_calendar(calendar_path)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    for row in rows:
        ly = int(row["lunar_year"])
        lm = int(row["lunar_month"])
        ld = int(row["lunar_day"])
        is_leap = row.get("lunar_leap", "false").strip().lower() == "true"
        if is_leap:
            continue
        if ly == lunar_year - 1 and lm == 12 and ld == 23:
            start_date = row["date"]
        elif ly == lunar_year and lm == 1 and ld == 10:
            end_date = row["date"]
    if not start_date or not end_date:
        raise ValueError(f"Could not resolve Tet range for lunar year {lunar_year} from {calendar_path}")
    return start_date, end_date


def open_sqlite_ro(path: Union[str, Path]) -> sqlite3.Connection:
    """Open a SQLite file in strict read-only URI mode and register VN parse UDFs."""
    resolved = Path(path).resolve()
    con = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    con.create_function("parse_vn_date", 1, lambda x: parse_vn_date(x))
    con.create_function("parse_vn_date", 2, lambda x, y: parse_vn_date(x, int(y) if y is not None else None))
    con.create_function("parse_vn_number", 1, lambda x: parse_vn_number(x))
    return con
