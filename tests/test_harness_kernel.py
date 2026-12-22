"""Unit & integration tests for dates.py and PersistentKernel (Pandas & DuckDB engines)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from datamate.harness.dates import LunarCalendar, Period, first_days_of_month, last_n_days, month, quarter, week_of
from datamate.harness.kernel import PersistentKernel, _detect_date_like_string, _rewrite_duckdb_sql


def test_dates_toolkit_and_lunar() -> None:
    p = month(2025, 2)
    assert p.start == dt.date(2025, 2, 1)
    assert p.end == dt.date(2025, 2, 28)
    assert p.days == 28

    s = pd.Series(["2025-01-31", "2025-02-01", "2025-02-28", "2025-03-01", None])
    assert p.mask(s).tolist() == [False, True, True, False, False]

    q1 = quarter(2025, 1)
    assert (q1.start_iso, q1.end_iso) == ("2025-01-01", "2025-03-31")

    wk = week_of("2025-03-05", week_start=0)  # Wed -> Mon 2025-03-03..Sun 2025-03-09
    assert (wk.start_iso, wk.end_iso) == ("2025-03-03", "2025-03-09")

    lnd_inc = last_n_days(7, "2025-03-10", include_end=True)
    assert (lnd_inc.start_iso, lnd_inc.end_iso) == ("2025-03-04", "2025-03-10")
    lnd_exc = last_n_days(7, "2025-03-10", include_end=False)
    assert (lnd_exc.start_iso, lnd_exc.end_iso) == ("2025-03-03", "2025-03-09")

    mtd = first_days_of_month("2025-02-28", 30)
    assert mtd.end == dt.date(2025, 2, 28)

    cal_path = Path(__file__).resolve().parents[1] / "data/train/calendar.csv"
    if cal_path.is_file():
        lc = LunarCalendar(cal_path)
        tet2025 = lc.tet(2025)
        assert tet2025.start < tet2025.end
        assert tet2025.days > 15


def test_persistent_kernel_pandas_and_duckdb(tmp_path: Path) -> None:
    pq_dir = tmp_path / "pq"
    pq_dir.mkdir()
    df = pd.DataFrame(
        {
            "ngay": ["2025-03-01", "2025-03-02", "2025-03-05"],
            "tien": [100000, 250000, 50000],
            "trang_thai": ["hoàn thành", "hoàn thành", "huỷ"],
        }
    )
    df.to_parquet(pq_dir / "sales.parquet", index=False)

    # 1. Pandas engine: persistent variables + frozen clock + trailing expr eval + soft warning + normalization
    with PersistentKernel(
        parquet_dir=pq_dir,
        as_of_date="2025-03-03",
        engine="pandas",
        timeout_sec=10,
        max_output_chars=300,
    ) as k:
        r1 = k.execute("valid = sales[(sales['trang_thai'] == 'hoàn thành') & (sales['ngay'] <= AS_OF_DATE)]\nlen(valid)")
        assert r1.ok, r1.error
        assert "2" in r1.output

        # Variable `valid` must persist in next execute() call, and today must be frozen to 2025-03-03
        r2 = k.execute("print(today.isoformat())\nint(valid['tien'].sum())")
        assert r2.ok, r2.error
        assert "2025-03-03" in r2.output
        assert "350000" in r2.output

        # Long output clipping
        r_clip = k.execute("print('A' * 1000)")
        assert r_clip.ok
        assert "truncated" in r_clip.output

        # Soft warning on 0, then accepted on confirmation
        s_warn = k.submit_answer("number", 0)
        assert not s_warn["accepted"]
        assert "soft_warning" in s_warn
        s_conf = k.submit_answer("number", 0)
        assert s_conf["accepted"]

        # Date dd/mm/yyyy normalization + final submit
        s_date = k.submit_answer("date", "03/03/2025")
        assert s_date["accepted"]
        assert s_date["record"] == {"type": "date", "answer": "2025-03-03"}

    # 2. DuckDB engine: SQL view query + timeout enforcement
    with PersistentKernel(
        parquet_dir=pq_dir,
        as_of_date="2025-03-03",
        engine="duckdb",
        timeout_sec=1,
    ) as kd:
        r_sql = kd.execute("res = q(\"SELECT SUM(tien) AS s FROM sales WHERE trang_thai = 'hoàn thành'\")\nint(res['s'].iloc[0])")
        assert r_sql.ok, r_sql.error
        assert "350000" in r_sql.output

        r_to = kd.execute("import time\ntime.sleep(3)", timeout_sec=1)
        assert not r_to.ok
        assert r_to.timed_out


def test_rewrite_duckdb_sql_vietnamese_columns_and_backticks() -> None:
    cols = [
        "Ngày",
        "Ngày__raw",
        "Sản phẩm",
        "Quy ra ĐV lẻ__number",
        "Đơn giá (đ)",
        "Đơn giá (đ)__number",
        "No.",
        "trang_thai",
    ]
    tables = ["ban_hang"]

    # Unquoted Vietnamese & spaced columns are quoted while single-quoted values & ASCII keywords stay intact
    sql1 = "SELECT Sản phẩm, SUM(Quy ra ĐV lẻ__number) AS qty FROM ban_hang WHERE trang_thai = 'đã lấy' AND Ngày >= '2025-06-01'"
    out1 = _rewrite_duckdb_sql(sql1, cols, tables)
    assert '"Sản phẩm"' in out1
    assert 'SUM("Quy ra ĐV lẻ__number")' in out1
    assert '"Ngày" >= \'2025-06-01\'' in out1
    assert "trang_thai = 'đã lấy'" in out1
    assert "SELECT " in out1

    # Longest-first match: Ngày__raw must not split into "Ngày"__raw, and Đơn giá (đ)__number stays whole
    sql2 = "SELECT Ngày__raw, Đơn giá (đ)__number, d.No. FROM ban_hang d"
    out2 = _rewrite_duckdb_sql(sql2, cols, tables)
    assert '"Ngày__raw"' in out2
    assert '"Đơn giá (đ)__number"' in out2
    assert 'd."No."' in out2

    # Already double-quoted identifiers, single-quoted literals, and comments remain untouched
    sql3 = "SELECT \"Sản phẩm\", 'Sản phẩm' AS lbl -- Sản phẩm\nFROM ban_hang /* Quy ra ĐV lẻ__number */"
    out3 = _rewrite_duckdb_sql(sql3, cols, tables)
    assert out3 == sql3

    # MySQL-style backticks are converted to DuckDB double quotes
    sql4 = "SELECT `Sản phẩm`, SUM(`Quy ra ĐV lẻ__number`) FROM `ban_hang`"
    out4 = _rewrite_duckdb_sql(sql4, cols, tables)
    assert out4 == 'SELECT "Sản phẩm", SUM("Quy ra ĐV lẻ__number") FROM "ban_hang"'


def test_duckdb_kernel_resilience_and_date_string_soft_warning(tmp_path: Path) -> None:
    pq_dir = tmp_path / "pq_vn"
    pq_dir.mkdir()
    pd.DataFrame(
        {
            "Ngày": ["2025-06-01", "2025-06-15", "2025-07-01"],
            "Ngày__raw": ["01/06/2025", "15/06/2025", "01/07/2025"],
            "Sản phẩm": ["Gạch ống 8x8x18 Tuynel", "Xi măng Hà Tiên", "Gạch ống 8x8x18 Tuynel"],
            "Quy ra ĐV lẻ__number": [1000, 200, 500],
            "trang_thai": ["đã lấy", "đã lấy", "Đã hủy đơn"],
        }
    ).to_parquet(pq_dir / "ban_hang.parquet", index=False)

    assert _detect_date_like_string("3/2026") == "2026-03"
    assert _detect_date_like_string("tháng 3 năm 2026") == "2026-03"
    assert _detect_date_like_string("15/08/2026") == "2026-08-15"
    assert _detect_date_like_string("Gạch ống 8x8x18 Tuynel") is None

    with PersistentKernel(parquet_dir=pq_dir, as_of_date="2026-06-21", engine="duckdb", timeout_sec=15) as kd:
        # 1. Unquoted Vietnamese column names work directly in q()
        r1 = kd.execute(
            "res = q(\"SELECT Sản phẩm, SUM(Quy ra ĐV lẻ__number) AS qty FROM ban_hang "
            "WHERE Ngày BETWEEN '2025-06-01' AND '2025-06-30' AND trang_thai = 'đã lấy' "
            "GROUP BY Sản phẩm ORDER BY qty DESC\")\n"
            "res.iloc[0].to_dict()"
        )
        assert r1.ok, r1.error
        assert "Gạch ống 8x8x18 Tuynel" in r1.output
        assert "1000" in r1.output

        # 2. Backtick SQL also works
        r_bt = kd.execute("int(q('SELECT SUM(`Quy ra ĐV lẻ__number`) AS s FROM `ban_hang`').iloc[0, 0])")
        assert r_bt.ok, r_bt.error
        assert "1700" in r_bt.output

        # 3. Relative & PARQUET_DIR-prefixed pd.read_parquet and read_table resolve safely
        r_rp = kd.execute(
            "a = len(pd.read_parquet('ban_hang.parquet'))\n"
            "b = len(pd.read_parquet('PARQUET_DIR/ban_hang.parquet'))\n"
            "c = len(read_table('ban_hang'))\n"
            "(a, b, c)"
        )
        assert r_rp.ok, r_rp.error
        assert "(3, 3, 3)" in r_rp.output

        # 4. Overwriting `q` triggers recovery hint and restores `q` for the next cell
        r_ow = kd.execute("q = q('SELECT 1 AS x')\nq('SELECT 2 AS y')")
        assert not r_ow.ok
        assert "khôi phục lại hàm `q(sql)`" in r_ow.error
        r_after = kd.execute("int(q('SELECT 42 AS z').iloc[0, 0])")
        assert r_after.ok, r_after.error
        assert "42" in r_after.output

        # 5. Overwriting `con` triggers recovery hint and restores `con`
        r_con = kd.execute("import duckdb\ncon = duckdb.connect()\ncon.execute('SELECT * FROM ban_hang')")
        assert not r_con.ok
        assert "khôi phục kết nối `con`" in r_con.error
        r_con_ok = kd.execute("len(con.execute('SELECT * FROM ban_hang').df())")
        assert r_con_ok.ok, r_con_ok.error
        assert "3" in r_con_ok.output

        # 6. Soft warning when submitting month/date as type="string"
        w1 = kd.submit_answer("string", "3/2026")
        assert not w1["accepted"]
        assert "soft_warning" in w1
        assert "2026-03" in w1["soft_warning"]

        # Submitting with corrected type="date" succeeds immediately
        ok_date = kd.submit_answer("date", "tháng 3 năm 2026")
        assert ok_date["accepted"]
        assert ok_date["record"] == {"type": "date", "answer": "2026-03"}

        # Normal product string does not trigger date warning
        ok_str = kd.submit_answer("string", "Gạch ống 8x8x18 Tuynel")
        assert ok_str["accepted"]
