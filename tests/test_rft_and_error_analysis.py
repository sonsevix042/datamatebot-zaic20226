import unittest

from datamate.benchmark.error_analysis import analyze_errors
from datamate.benchmark.rft_filter import filter_rft_trajectories, inspect_code_for_false_positive


class TestRFTAndErrorAnalysis(unittest.TestCase):
    def test_ast_anti_false_positive_filter(self):
        gold_bool = {"id": "q1", "type": "boolean", "answer": True}
        gold_unans = {"id": "q2", "type": "unanswerable", "answer": None}
        gold_zero = {"id": "q3", "type": "number", "answer": 0}
        gold_num = {"id": "q4", "type": "number", "answer": 150000}

        # Reject hardcoded guesses without data access
        ok, _ = inspect_code_for_false_positive("ANSWER_TYPE = 'boolean'\nANSWER = True", gold_bool)
        self.assertFalse(ok)
        ok, _ = inspect_code_for_false_positive("ANSWER_TYPE = 'unanswerable'\nANSWER = None", gold_unans)
        self.assertFalse(ok)
        ok, _ = inspect_code_for_false_positive("ANSWER_TYPE = 'number'\nANSWER = 0", gold_zero)
        self.assertFalse(ok)

        # Reject touching CLEAN_FILES without any conditional/comparison logic for boolean
        ok, _ = inspect_code_for_false_positive(
            "p = CLEAN_FILES[0]\nANSWER_TYPE = 'boolean'\nANSWER = True",
            gold_bool,
        )
        self.assertFalse(ok)

        # Accept genuine code reading data & computing
        good_bool = """
import csv
with CLEAN_FILES[0].open('r', encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
ANSWER_TYPE = 'boolean'
ANSWER = any(r['status'] == 'Hoàn thành' for r in rows)
"""
        self.assertTrue(inspect_code_for_false_positive(good_bool, gold_bool)[0])

        good_sql = """
con = open_sqlite_ro(CLEAN_FILES[0])
val = con.execute("SELECT COALESCE(SUM(tong), 0) FROM don_hang").fetchone()[0]
ANSWER_TYPE = "number"
ANSWER = int(val)
"""
        self.assertTrue(inspect_code_for_false_positive(good_sql, gold_num)[0])

    def test_filter_rft_trajectories_dedup_cap_and_token_budget(self):
        gold_map = {
            "q1": {"id": "q1", "type": "number", "answer": 500},
            "q2": {"id": "q2", "type": "boolean", "answer": True},
        }
        good_code_1 = "import csv\nrows=list(csv.DictReader(CLEAN_FILES[0].open()))\nANSWER_TYPE='number'\nANSWER=500"
        good_code_2 = "import csv\nwith CLEAN_FILES[0].open() as f:\n    r=list(csv.DictReader(f))\nANSWER_TYPE='number'\nANSWER=sum(500 for _ in [1])"
        good_code_3 = "import csv\nwith CLEAN_FILES[0].open() as f:\n    x=len(list(csv.DictReader(f)))\nANSWER_TYPE='number'\nANSWER=500"
        raw = [
            # q1 wrong
            {"id": "q1", "business_id": "b1", "turns": 1, "record": {"type": "number", "answer": 999}, "code": good_code_1, "messages": [{"role": "user", "content": "hi"}]},
            # q1 duplicate 2-turn & 1-turn
            {"id": "q1", "business_id": "b1", "turns": 2, "record": {"type": "number", "answer": 500}, "code": good_code_1, "messages": [{"role": "user", "content": "hi"}]},
            {"id": "q1", "business_id": "b1", "turns": 1, "record": {"type": "number", "answer": 500}, "code": good_code_1, "messages": [{"role": "user", "content": "hi"}]},
            {"id": "q1", "business_id": "b1", "turns": 1, "record": {"type": "number", "answer": 500}, "code": good_code_2, "messages": [{"role": "user", "content": "hi"}]},
            {"id": "q1", "business_id": "b1", "turns": 1, "record": {"type": "number", "answer": 500}, "code": good_code_3, "messages": [{"role": "user", "content": "hi"}]},
            # q2 false positive (no data access)
            {"id": "q2", "business_id": "b1", "turns": 1, "record": {"type": "boolean", "answer": True}, "code": "ANSWER_TYPE='boolean'\nANSWER=True", "messages": [{"role": "user", "content": "hi"}]},
            # q1 over token budget
            {"id": "q1", "business_id": "b1", "turns": 1, "record": {"type": "number", "answer": 500}, "code": good_code_3, "messages": [{"role": "user", "content": "x" * 25000}]},
        ]
        kept, stats = filter_rft_trajectories(raw, gold_map, max_per_question=2, max_tokens=6144)
        self.assertEqual(len(kept), 2)
        self.assertEqual(stats["unique_questions_covered"], 1)
        self.assertEqual(stats["dropped"]["wrong_score"], 1)
        self.assertEqual(stats["dropped"]["false_positive_ast"], 1)
        self.assertEqual(stats["dropped"]["over_token_budget"], 1)

        # Verify exact tokenizer hook when provided
        class _DummyTok:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
                return " ".join(m.get("content", "") for m in messages)

            def encode(self, text, add_special_tokens=False):
                return text.split()

        tok_raw = [
            {"id": "q1", "business_id": "b1", "turns": 1, "record": {"type": "number", "answer": 500}, "code": good_code_1, "messages": [{"role": "user", "content": "a b c"}]},
            {"id": "q1", "business_id": "b1", "turns": 1, "record": {"type": "number", "answer": 500}, "code": good_code_2, "messages": [{"role": "user", "content": " ".join(["w"] * 50)}]},
        ]
        tok_kept, tok_stats = filter_rft_trajectories(tok_raw, gold_map, max_per_question=2, max_tokens=20, tokenizer=_DummyTok())
        self.assertEqual(len(tok_kept), 1)
        self.assertEqual(tok_stats["dropped"]["over_token_budget"], 1)

    def test_error_analysis_and_go_no_go_gate(self):
        golds = [
            {"id": "q1", "type": "number", "answer": 100},
            {"id": "q2", "type": "number", "answer": 200},
            {"id": "q3", "type": "number", "answer": 300},
            {"id": "q4", "type": "unanswerable", "answer": None},
        ]
        qs = {
            "q1": {"id": "q1", "business_id": "b1"},
            "q2": {"id": "q2", "business_id": "b1"},
            "q3": {"id": "q3", "business_id": "b2"},
            "q4": {"id": "q4", "business_id": "b2"},
        }
        preds = {
            "q1": {"id": "q1", "type": "number", "answer": 999, "_meta": {"error_type": "ok"}},
            "q2": {
                "id": "q2",
                "type": "abstain",
                "_meta": {
                    "error_type": "runtime_error",
                    "stderr": "Traceback (most recent call last):\n  File 'solve_task.py', line 5, in <module>\n    df['ThanhTien']\n    ~~^^^^^^^^^^^^^\nKeyError: 'ThanhTien'",
                },
            },
            "q3": {
                "id": "q3",
                "type": "abstain",
                "_meta": {
                    "error_type": "runtime_error",
                    "stderr": "Traceback (most recent call last):\n  File 'solve_task.py', line 9, in <module>\n    float('79k')\nValueError: could not convert string to float: '79k'\n~~~~~~~~",
                },
            },
            "q4": {"id": "q4", "type": "unanswerable", "reason": "ok", "_meta": {"error_type": "ok"}},
        }
        rep = analyze_errors(preds, golds, qs)
        self.assertEqual(rep["failure_buckets"]["logic_or_rule_error"], 1)
        self.assertEqual(rep["failure_buckets"]["schema_or_column_mismatch"], 1)
        self.assertEqual(rep["failure_buckets"]["dirty_vn_data"], 1)
        self.assertEqual(rep["failure_buckets"]["correct"], 1)
        self.assertEqual(rep["go_no_go_recommendation"]["decision"], "GO_FULL_WEEK3_RFT_SFT")
        top_lines = [line for line, _ in rep["top_stderr_lines"]]
        self.assertIn("KeyError: 'ThanhTien'", top_lines)
        self.assertIn("ValueError: could not convert string to float: '79k'", top_lines)
        self.assertNotIn("~~~~~~~~", top_lines)


if __name__ == "__main__":
    unittest.main()
