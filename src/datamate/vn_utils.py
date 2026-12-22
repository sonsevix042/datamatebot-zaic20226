"""Backward-compatible shim: use `datamate.core.vn_utils`."""

from .core.vn_utils import (  # noqa: F401
    get_tet_range,
    load_calendar,
    normalize_for_match,
    normalize_vi_text,
    open_sqlite_ro,
    parse_qty_and_unit,
    parse_vn_date,
    parse_vn_datetime,
    parse_vn_number,
    round_half_up,
    round_half_up_int,
)
