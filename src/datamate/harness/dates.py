"""Calendar, date period, and LunarCalendar toolkit for DataMate persistent kernels."""

from __future__ import annotations

import calendar
import csv
import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import pandas as pd

from ..core.vn_utils import parse_vn_date

DateLike = Union[dt.date, dt.datetime, pd.Timestamp, str]


def to_date(val: DateLike) -> dt.date:
    """Convert date/datetime/Timestamp/ISO or VN date string to `datetime.date`."""
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    iso = parse_vn_date(val)
    if not iso:
        raise ValueError(f"Không parse được ngày: {val!r}")
    return dt.date.fromisoformat(iso)


@dataclass(frozen=True)
class Period:
    """Closed date interval [start, end] with helper mask for pandas Series."""

    start: dt.date
    end: dt.date

    def __post_init__(self) -> None:
        s = to_date(self.start)
        e = to_date(self.end)
        object.__setattr__(self, "start", s)
        object.__setattr__(self, "end", e)
        if s > e:
            raise ValueError(f"Period invalid: start {s} > end {e}")

    @property
    def start_iso(self) -> str:
        return self.start.isoformat()

    @property
    def end_iso(self) -> str:
        return self.end.isoformat()

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def __contains__(self, item: Any) -> bool:
        try:
            d = to_date(item)
        except Exception:
            return False
        return self.start <= d <= self.end

    def __iter__(self) -> Iterator[str]:
        yield self.start_iso
        yield self.end_iso

    def mask(self, series: pd.Series) -> pd.Series:
        """Return boolean mask for rows whose date falls in [start, end] (inclusive)."""
        s_iso = self.start_iso
        e_iso = self.end_iso
        if pd.api.types.is_datetime64_any_dtype(series):
            dates_s = series.dt.date
            return (dates_s >= self.start) & (dates_s <= self.end)

        def _in_range(v: Any) -> bool:
            if v is None or (isinstance(v, float) and pd.isna(v)):
                return False
            if isinstance(v, dt.datetime):
                d = v.date()
                return self.start <= d <= self.end
            if isinstance(v, dt.date):
                return self.start <= v <= self.end
            sv = str(v).strip()
            if len(sv) >= 10 and sv[4:5] == "-" and sv[7:8] == "-":
                d10 = sv[:10]
                return s_iso <= d10 <= e_iso
            iso = parse_vn_date(sv)
            return bool(iso and s_iso <= iso <= e_iso)

        return series.map(_in_range).astype(bool)


def day(val: DateLike) -> dt.date:
    return to_date(val)


def shift(val: DateLike, days: int) -> dt.date:
    return to_date(val) + dt.timedelta(days=int(days))


def month(y: int, m: int) -> Period:
    last_d = calendar.monthrange(int(y), int(m))[1]
    return Period(dt.date(int(y), int(m), 1), dt.date(int(y), int(m), last_d))


def quarter(y: int, q: int) -> Period:
    qi = int(q)
    if qi not in (1, 2, 3, 4):
        raise ValueError(f"Quý phải trong 1..4, nhận {q}")
    m_start = (qi - 1) * 3 + 1
    m_end = m_start + 2
    last_d = calendar.monthrange(int(y), m_end)[1]
    return Period(dt.date(int(y), m_start, 1), dt.date(int(y), m_end, last_d))


def year(y: int) -> Period:
    return Period(dt.date(int(y), 1, 1), dt.date(int(y), 12, 31))


def first_days_of_month(ref: DateLike, day_cap: Optional[int] = None) -> Period:
    """Return [YYYY-MM-01, clamped(YYYY-MM-day_cap)] for comparing month-to-date periods."""
    d = to_date(ref)
    cap = d.day if day_cap is None else int(day_cap)
    last_d = calendar.monthrange(d.year, d.month)[1]
    return Period(dt.date(d.year, d.month, 1), dt.date(d.year, d.month, min(cap, last_d)))


def week_of(ref: DateLike, week_start: int) -> Period:
    """Return 7-day Period containing `ref`. `week_start` MUST be explicit (0=Mon .. 6=Sun)."""
    ws = int(week_start)
    if not (0 <= ws <= 6):
        raise ValueError(f"week_start phải trong 0..6 (0=Thứ 2, 6=Chủ nhật), nhận {week_start}")
    d = to_date(ref)
    offset = (d.weekday() - ws) % 7
    start = d - dt.timedelta(days=offset)
    return Period(start, start + dt.timedelta(days=6))


def last_n_days(n: int, end: DateLike, include_end: bool) -> Period:
    """Return N-day Period ending at `end` (if include_end=True) or `end - 1` (if False)."""
    n_int = int(n)
    if n_int <= 0:
        raise ValueError(f"n phải > 0, nhận {n}")
    end_d = to_date(end)
    if include_end:
        return Period(end_d - dt.timedelta(days=n_int - 1), end_d)
    prev_end = end_d - dt.timedelta(days=1)
    return Period(prev_end - dt.timedelta(days=n_int - 1), prev_end)


class LunarCalendar:
    """Lookup helper backed by DataMate `calendar.csv`."""

    def __init__(self, calendar_path: Union[str, Path]) -> None:
        self.path = Path(calendar_path)
        self.rows: list[dict[str, str]] = []
        self._by_solar: Dict[str, dict[str, str]] = {}
        self._by_lunar: Dict[Tuple[int, int, int, bool], str] = {}
        with self.path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                self.rows.append(row)
                sdate = row["date"].strip()
                self._by_solar[sdate] = row
                key = (
                    int(row["lunar_year"]),
                    int(row["lunar_month"]),
                    int(row["lunar_day"]),
                    row.get("lunar_leap", "false").strip().lower() == "true",
                )
                self._by_lunar[key] = sdate

    def lookup(self, solar_date: DateLike) -> Optional[dict[str, str]]:
        return self._by_solar.get(to_date(solar_date).isoformat())

    def find(self, lunar_year: int, lunar_month: int, lunar_day: int, leap: bool = False) -> dt.date:
        key = (int(lunar_year), int(lunar_month), int(lunar_day), bool(leap))
        sdate = self._by_lunar.get(key)
        if not sdate:
            raise ValueError(f"Không tìm thấy ngày âm {key} trong {self.path}")
        return dt.date.fromisoformat(sdate)

    def tet(self, lunar_year: int) -> Period:
        """Rulebook §2: 23rd of lunar month 12 of (Y - 1) through 10th of lunar month 1 of Y."""
        ly = int(lunar_year)
        start = self.find(ly - 1, 12, 23, leap=False)
        end = self.find(ly, 1, 10, leap=False)
        return Period(start, end)

    def before_tet(self, lunar_year: int) -> Period:
        """Equal-length period immediately preceding Tet of `lunar_year`."""
        t = self.tet(lunar_year)
        end = t.start - dt.timedelta(days=1)
        start = end - dt.timedelta(days=t.days - 1)
        return Period(start, end)
