import unittest
from pathlib import Path

from datamate.vn_utils import (
    get_tet_range,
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

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestVnUtils(unittest.TestCase):
    def test_parse_vn_number_messy_formats(self):
        self.assertEqual(parse_vn_number("79k"), 79000)
        self.assertEqual(parse_vn_number("79K"), 79000)
        self.assertEqual(parse_vn_number("50.000đ"), 50000)
        self.assertEqual(parse_vn_number("129 000"), 129000)
        self.assertEqual(parse_vn_number("560,000"), 560000)
        self.assertEqual(parse_vn_number("1,5tr"), 1500000)
        self.assertEqual(parse_vn_number("(15.000)"), -15000)
        self.assertEqual(parse_vn_number("12,5"), 12.5)
        self.assertIsNone(parse_vn_number(True))
        self.assertIsNone(parse_vn_number("--"))
        # Infix tr / k, decimal comma with 3 digits + tr, and non-money unit "2 m"
        self.assertEqual(parse_vn_number("1tr090"), 1090000)
        self.assertEqual(parse_vn_number("1tr156"), 1156000)
        self.assertEqual(parse_vn_number("1tr5"), 1500000)
        self.assertEqual(parse_vn_number("1,156tr"), 1156000)
        self.assertEqual(parse_vn_number("12,3456tr"), 12345600)
        self.assertEqual(parse_vn_number("79k5"), 79500)
        self.assertIsNone(parse_vn_number("2 m"))

    def test_parse_vn_date_formats(self):
        self.assertEqual(parse_vn_date("2025-02-01 08:54:32"), "2025-02-01")
        self.assertEqual(parse_vn_date("01/02/2025"), "2025-02-01")
        self.assertEqual(parse_vn_date("1 thg 6 2025"), "2025-06-01")
        self.assertEqual(parse_vn_date("ngày 1 thg 6 2025"), "2025-06-01")
        self.assertEqual(parse_vn_date("45689"), "2025-02-01")
        self.assertEqual(parse_vn_date("45689.25256944444"), "2025-02-01")
        self.assertEqual(parse_vn_date(45689), "2025-02-01")
        self.assertEqual(parse_vn_date("15/08", default_year=2025), "2025-08-15")
        self.assertIsNone(parse_vn_date("15/08", default_year=None))
        self.assertEqual(parse_vn_datetime("45689.25256944444"), "2025-02-01 06:03:42")
        self.assertEqual(parse_vn_datetime("01/02/2025 07:15:59"), "2025-02-01 07:15:59")

    def test_parse_qty_and_unit(self):
        self.assertEqual(parse_qty_and_unit("2 xe 4m3"), (2.0, "xe 4m3"))
        self.assertEqual(parse_qty_and_unit("1 thùng"), (1.0, "thùng"))
        self.assertEqual(parse_qty_and_unit("1,5 kg"), (1.5, "kg"))
        self.assertEqual(parse_qty_and_unit(3), (3.0, None))

    def test_rounding_half_up(self):
        self.assertEqual(round_half_up_int(125.5), 126)
        self.assertEqual(round_half_up_int(126.5), 127)
        self.assertEqual(round_half_up(12.345, 2), 12.35)
        with self.assertRaises(ValueError):
            round_half_up_int("5,000825,000300,000")
        with self.assertRaises(ValueError):
            round_half_up_int(float("nan"))

    def test_open_sqlite_ro_udfs(self):
        biz123_db = REPO_ROOT / "data/train/data/biz_123/pos.sqlite"
        if not biz123_db.exists():
            self.skipTest("data/ not present")
        con = open_sqlite_ro(biz123_db)
        try:
            row = con.execute(
                "SELECT parse_vn_date('1 thg 1 2025'), parse_vn_date('45689'), parse_vn_number('51.200đ'), parse_vn_number('1tr090')"
            ).fetchone()
            self.assertEqual(row, ("2025-01-01", "2025-02-01", 51200, 1090000))
        finally:
            con.close()

    def test_text_normalization(self):
        self.assertEqual(normalize_vi_text("Rau  muống\t xào"), "Rau muống xào")
        self.assertEqual(normalize_for_match("Sting dâu (330ml)!"), "stingdâu330ml")
        self.assertNotEqual(normalize_for_match("Sting dầu 330ml"), normalize_for_match("Sting dâu 330ml"))

    def test_get_tet_range_real_calendar(self):
        cal = REPO_ROOT / "data/train/calendar.csv"
        if cal.exists():
            start, end = get_tet_range(cal, 2025)
            self.assertEqual(start, "2025-01-22")
            self.assertEqual(end, "2025-02-07")


if __name__ == "__main__":
    unittest.main()
