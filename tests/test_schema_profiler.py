import tempfile
import unittest
from pathlib import Path

from datamate.core.schema_profiler import format_schema_card_md, profile_business

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSchemaProfiler(unittest.TestCase):
    def test_biz123_no_table_truncation_and_pii_safe_uniques(self):
        biz123 = REPO_ROOT / "data/train/data/biz_123"
        if not biz123.exists():
            self.skipTest("data/ not present")

        prof = profile_business(biz123)
        md = format_schema_card_md(prof, max_chars=7000)
        self.assertNotIn("[Schema truncated]", md)

        expected_tables = [
            "chi_nhanh",
            "chi_tiet_don",
            "chi_tiet_don_lo",
            "chi_tiet_nhap",
            "don_hang",
            "don_vi_sp",
            "khach_hang",
            "lich_su_gia",
            "lo_hang",
            "nha_cung_cap",
            "nhan_vien",
            "phieu_nhap",
            "san_pham",
            "thanh_toan",
            "the_kho",
            "thong_tin_thuoc",
            "tra_hang",
        ]
        for tbl in expected_tables:
            self.assertIn(f"`{tbl}`", md, msg=f"Missing table {tbl} in biz_123 Schema Card")

        sqlite_info = prof["files"][0]
        tables_by_name = {t["table"]: t for t in sqlite_info["tables"]}
        dh_uniques = tables_by_name["don_hang"]["categorical_uniques"]
        self.assertIn("TinhTrang", dh_uniques)
        self.assertIn("PhuongThucTT", dh_uniques)

        # PII columns in khach_hang must NEVER appear in categorical_uniques
        kh_uniques = tables_by_name["khach_hang"]["categorical_uniques"]
        for pii_col in ("cccd", "SoDienThoai", "email", "DiaChiLienHe", "TenGoi"):
            self.assertNotIn(pii_col, kh_uniques)

    def test_dev013_merged_header_and_all_quanly_sheets(self):
        dev013 = REPO_ROOT / "data/public_test/data/dev_013"
        if not dev013.exists():
            self.skipTest("data/ not present")

        prof = profile_business(dev013)
        md = format_schema_card_md(prof, max_chars=7000)
        self.assertNotIn("[Schema truncated]", md)
        self.assertIn("header gộp 2 dòng", md)
        self.assertIn("KhuyenMai", md)

    def test_zero_readme_mode_on_demo_data(self):
        cafe_demo = REPO_ROOT / "demo_data/cafe_saigon_demo"
        if not cafe_demo.exists():
            self.skipTest("demo_data not generated yet")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_shop = Path(tmp) / "uploaded_no_readme"
            tmp_shop.mkdir()
            (tmp_shop / "ban_hang_2026.csv").write_bytes((cafe_demo / "ban_hang_2026.csv").read_bytes())

            prof = profile_business(tmp_shop)
            self.assertEqual(prof["readme"], "")
            md = format_schema_card_md(prof)
            self.assertNotIn("README nghiệp vụ", md)
            self.assertIn("ban_hang_2026.csv", md)
            self.assertIn("Trạng thái=", md)
            self.assertNotIn("Khách hàng=", md)

    def test_real_shop_headers_split_sheets_pii_and_format_hints(self):
        data_root = REPO_ROOT / "data"
        if not data_root.exists():
            self.skipTest("data/ not present")

        # biz_118: header=3 for Bảng kê phiếu giao hàng & So_chi_tiet_ban_hang
        md118 = format_schema_card_md(profile_business(data_root / "train/data/biz_118"), max_chars=7000)
        self.assertIn("header=3", md118)
        self.assertIn("Ngày giao hàng", md118)
        self.assertIn("'Ngày'", md118)

        # biz_122: header=2 and distinct sheet list for DonHang_ChiTiet_2026.xlsx
        md122 = format_schema_card_md(profile_business(data_root / "train/data/biz_122"), max_chars=7000)
        self.assertIn("header=2", md122)
        self.assertIn("DonHang_ChiTiet_2026.xlsx", md122)
        self.assertIn("T06-2026", md122)

        # biz_106: header=2 and numeric 'Tồn lớn nhất' NOT masked as <PII>
        md106 = format_schema_card_md(profile_business(data_root / "train/data/biz_106"), max_chars=7000)
        self.assertIn("header=2", md106)
        self.assertIn("999999999", md106)

        # biz_123: NgayLap dirty date hint preserved on SQLite
        md123 = format_schema_card_md(profile_business(data_root / "train/data/biz_123"), max_chars=7000)
        self.assertIn("NgayLap", md123)
        self.assertIn("parse_vn_date", md123)

        # biz_127: masks Khách hàng (tên) & Sinh nhật, detects exact duplicates
        prof127 = profile_business(data_root / "train/data/biz_127")
        md127 = format_schema_card_md(prof127, max_chars=7000)
        kh_row = next(f for f in prof127["files"] if f["file"] == "khach_hang.csv")["sample_rows"][0]
        kh_cols = next(f for f in prof127["files"] if f["file"] == "khach_hang.csv")["columns"]
        self.assertEqual(kh_row[kh_cols.index("Khách hàng (tên)")], "<PII>")
        self.assertEqual(kh_row[kh_cols.index("Sinh nhật")], "<PII>")
        self.assertIn("drop_duplicates", md127)

        # dev_005: header=3, dev_012: header=1
        md_dev5 = format_schema_card_md(profile_business(data_root / "public_test/data/dev_005"), max_chars=7000)
        self.assertIn("header=3", md_dev5)
        self.assertIn("Mã đơn hàng", md_dev5)
        md_dev12 = format_schema_card_md(profile_business(data_root / "public_test/data/dev_012"), max_chars=7000)
        self.assertIn("header=1", md_dev12)
        self.assertIn("'Xe'", md_dev12)
        self.assertIn("'Làm gì'", md_dev12)


if __name__ == "__main__":
    unittest.main()
