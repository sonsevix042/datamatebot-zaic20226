import unittest

from datamate.metrics import canonicalize_for_voting, evaluate_predictions, score_single, validate_prediction_record


class TestMetrics(unittest.TestCase):
    def test_format_validation_strict_rules(self):
        self.assertFalse(validate_prediction_record({"type": "number", "answer": True})[0])
        self.assertFalse(validate_prediction_record({"type": "number", "answer": "4820000"})[0])
        self.assertTrue(validate_prediction_record({"type": "number", "answer": 4820000})[0])
        self.assertTrue(validate_prediction_record({"type": "percent", "answer": 12.4})[0])
        self.assertTrue(validate_prediction_record({"type": "date", "answer": "2025-09"})[0])
        self.assertFalse(validate_prediction_record({"type": "date", "answer": "15/08/2026"})[0])
        self.assertTrue(validate_prediction_record({"type": "abstain"})[0])

    def test_score_all_types(self):
        # number & percent
        self.assertEqual(score_single({"type": "number", "answer": 100.0}, {"id": "1", "type": "number", "answer": 100})[0], 1)
        self.assertEqual(score_single({"type": "percent", "answer": 0.124}, {"id": "1", "type": "percent", "answer": 12.4})[0], -1)

        # string with alias & diacritics rule
        g_str = {"id": "2", "type": "string", "answer": "Sting dâu 330ml", "alias": ["SP001"]}
        self.assertEqual(score_single({"type": "string", "answer": "sting dâu 330ml"}, g_str)[0], 1)
        self.assertEqual(score_single({"type": "string", "answer": "SP001"}, g_str)[0], 1)
        self.assertEqual(score_single({"type": "string", "answer": "Sting dầu 330ml"}, g_str)[0], -1)

        # list ordered + per-item aliases
        g_list = {
            "id": "3",
            "type": "list",
            "answer": ["Cà phê sữa (M)", "Cà phê đen (M)"],
            "alias": [["SP0003"], ["SP0001"]],
        }
        self.assertEqual(score_single({"type": "list", "answer": ["SP0003", "Cà phê đen (M)"]}, g_list)[0], 1)
        self.assertEqual(score_single({"type": "list", "answer": ["Cà phê đen (M)", "Cà phê sữa (M)"]}, g_list)[0], -1)

        # table unordered rows + column matching + row alias
        g_tbl = {
            "id": "4",
            "type": "table",
            "answer": {"columns": ["khach_hang", "so_tien_no"], "rows": [["Đỗ Đức An", 404500], ["Bạch Dương Phúc", 116000]]},
            "alias": [["KH0124"], ["KH0099"]],
        }
        p_tbl_reordered = {
            "type": "table",
            "answer": {"columns": ["ten_khach", "no"], "rows": [["KH0099", 116000], ["Đỗ Đức An", 404500]]},
        }
        self.assertEqual(score_single(p_tbl_reordered, g_tbl)[0], 1)

        # unanswerable + invalid reason -> 0
        g_unans = {"id": "5", "type": "unanswerable", "answer": None}
        self.assertEqual(score_single({"type": "unanswerable", "reason": "thiếu dữ liệu"}, g_unans)[0], 1)
        self.assertEqual(score_single({"type": "unanswerable", "reason": 123}, g_unans)[0], 0)
        self.assertEqual(score_single({"type": "abstain"}, g_unans)[0], 0)

    def test_canonicalize_and_evaluate(self):
        k1 = canonicalize_for_voting({"type": "number", "answer": 100.0})
        k2 = canonicalize_for_voting({"type": "number", "answer": 100})
        self.assertEqual(k1, k2)

        golds = [
            {"id": "q1", "type": "number", "answer": 100},
            {"id": "q2", "type": "boolean", "answer": False},
            {"id": "q3", "type": "date", "answer": "2025-09"},
        ]
        preds = {
            "q1": {"id": "q1", "type": "number", "answer": 100},
            "q2": {"id": "q2", "type": "abstain"},
            "q3": {"id": "q3", "type": "date", "answer": "2025-10"},
        }
        res = evaluate_predictions(preds, golds)
        self.assertEqual(res["total_score"], 0)  # +1 + 0 - 1
        self.assertEqual(res["counts"], {"correct": 1, "abstain": 1, "wrong": 1})


if __name__ == "__main__":
    unittest.main()
