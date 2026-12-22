import unittest
from pathlib import Path

from datamate.core.hygiene import (
    assert_safe_for_external_api,
    find_mojibake_duplicates,
    is_competition_data_path,
    is_mojibake_name,
    list_business_files,
)
from datamate.core.rulebook import RulebookIndex

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRulebookAndPaths(unittest.TestCase):
    def test_rulebook_diff_and_prefix_cache_api(self):
        train_rb_path = REPO_ROOT / "data/train/rulebook.md"
        pub_rb_path = REPO_ROOT / "data/public_test/rulebook.md"
        if not (train_rb_path.exists() and pub_rb_path.exists()):
            self.skipTest("data/ not present")

        train_rb = RulebookIndex.from_file(train_rb_path)
        pub_rb = RulebookIndex.from_file(pub_rb_path)

        self.assertIn("Nhà thuốc", train_rb.industry_sections)
        self.assertNotIn("Sửa xe", train_rb.industry_sections)
        self.assertIn("Sửa xe", pub_rb.industry_sections)
        self.assertIn("Mẹ và bé", pub_rb.industry_sections)
        self.assertIn("Cửa hàng điện thoại", pub_rb.industry_sections)

        # Prefix-cache API: general rules are identical across the split; industry rules match per business
        gen_rules = pub_rb.get_general_rules()
        self.assertIn("## 1. Đơn hàng và doanh thu", gen_rules)
        self.assertIn("## 5. Kho, nhập hàng, giá vốn", gen_rules)
        self.assertIn("## 9. Đáp án & Format tóm tắt".lower(), gen_rules.lower())

        ind_rules = pub_rb.get_business_industry_rules(
            readme_text="Sổ sửa xe chủ tiệm tự ghi trên Excel, DanhSachTho.xlsx",
            schema_text="cột biển số, thợ",
        )
        self.assertIn("### Sửa xe", ind_rules)
        self.assertNotIn("### Nhà thuốc", ind_rules)

        # Legacy API still works
        selected = pub_rb.select_relevant_rules(
            question="Tháng 5/2026 tiệm sửa xe có bao nhiêu lượt xe do thợ Hùng làm?",
            readme_text="Sổ sửa xe chủ tiệm tự ghi trên Excel, DanhSachTho.xlsx",
            max_chars=7500,
        )
        self.assertLessEqual(len(selected), 7500)
        self.assertIn("### Sửa xe", selected)
        self.assertNotIn("### Nhà thuốc", selected)

    def test_mojibake_deduplication_real_data(self):
        data_root = REPO_ROOT / "data"
        if not data_root.exists():
            self.skipTest("data/ not present")

        dups = find_mojibake_duplicates(data_root)
        self.assertEqual(len(dups), 9)
        self.assertTrue(all(d["is_exact_duplicate"] == "true" for d in dups))

        biz115_clean = list_business_files(data_root / "train/data/biz_115")
        self.assertEqual(len(biz115_clean), 4)
        self.assertFalse(any(is_mojibake_name(p.name) for p in biz115_clean))

        dev001_clean = list_business_files(data_root / "public_test/data/dev_001")
        self.assertEqual(len(dev001_clean), 2)
        self.assertFalse(any(is_mojibake_name(p.name) for p in dev001_clean))

    def test_competition_data_guard(self):
        comp_biz = REPO_ROOT / "data/train/data/biz_101"
        if comp_biz.exists():
            self.assertTrue(is_competition_data_path(comp_biz))
            with self.assertRaises(PermissionError):
                assert_safe_for_external_api(comp_biz)

        demo_biz = REPO_ROOT / "demo_data/cafe_saigon_demo"
        self.assertFalse(is_competition_data_path(demo_biz))
        assert_safe_for_external_api(demo_biz)  # should not raise


if __name__ == "__main__":
    unittest.main()
