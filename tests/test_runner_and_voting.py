import os
import unittest
from pathlib import Path

from datamate.core.prompts import extract_python_code
from datamate.core.runner import run_python_code
from datamate.core.voting import AdaptiveVotingConfig, decide_voting_plan, vote_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRunnerAndVoting(unittest.TestCase):
    def test_runner_on_real_csv_and_sqlite(self):
        biz101 = REPO_ROOT / "data/train/data/biz_101"
        cal = REPO_ROOT / "data/train/calendar.csv"
        if biz101.exists():
            code_csv = """
import csv
with (BIZ_DIR / "ban_hang.csv").open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
ANSWER_TYPE = "number"
ANSWER = len(rows)
"""
            res = run_python_code(code_csv, biz101, "2026-08-24", cal, timeout_sec=10)
            self.assertTrue(res.ok, msg=res.stderr)
            self.assertEqual(res.record["type"], "number")
            self.assertGreater(res.record["answer"], 0)

        biz123 = REPO_ROOT / "data/train/data/biz_123"
        if biz123.exists():
            code_sql = """
con = open_sqlite_ro(BIZ_DIR / "pos.sqlite")
cnt = con.execute("SELECT COUNT(*) FROM san_pham").fetchone()[0]
con.close()
ANSWER_TYPE = "number"
ANSWER = int(cnt)
"""
            res = run_python_code(code_sql, biz123, "2026-06-28", cal, timeout_sec=10)
            self.assertTrue(res.ok, msg=res.stderr)
            self.assertEqual(res.record, {"type": "number", "answer": 80})

    def test_hardened_env_whitelist_and_chart_clarification(self):
        demo_dir = REPO_ROOT / "demo_data/cafe_saigon_demo"
        if not demo_dir.exists():
            self.skipTest("demo_data not generated yet")

        os.environ["DATAMATE_DUMMY_API_KEY"] = "secret-xyz-123"
        os.environ["HF_TOKEN"] = "hf_secret_abc"
        try:
            code = """
import os
leaked = bool(os.environ.get("DATAMATE_DUMMY_API_KEY") or os.environ.get("HF_TOKEN"))
CHART_SPEC = {"data": [{"type": "bar", "x": ["A"], "y": [1]}], "layout": {"title": "Test"}}
ANSWER_TYPE = "boolean"
ANSWER = leaked
"""
            res = run_python_code(code, demo_dir, "2026-08-31", calendar_path=None, timeout_sec=10)
            self.assertTrue(res.ok, msg=res.stderr)
            self.assertEqual(res.record, {"type": "boolean", "answer": False})
            self.assertIsNotNone(res.chart_spec)
            self.assertEqual(res.chart_spec["data"][0]["type"], "bar")

            clar_code = """
CLARIFICATION_QUESTION = "Tính trước hay sau giảm giá?"
ANSWER_TYPE = "abstain"
ANSWER = None
"""
            cres = run_python_code(clar_code, demo_dir, "2026-08-31", calendar_path=None, timeout_sec=10)
            self.assertTrue(cres.ok, msg=cres.stderr)
            self.assertEqual(cres.clarification, "Tính trước hay sau giảm giá?")
        finally:
            os.environ.pop("DATAMATE_DUMMY_API_KEY", None)
            os.environ.pop("HF_TOKEN", None)

    def test_runner_format_rejection_and_timeout(self):
        biz101 = REPO_ROOT / "data/train/data/biz_101"
        cal = REPO_ROOT / "data/train/calendar.csv"
        if not biz101.exists():
            self.skipTest("data/ not present")

        bad_res = run_python_code('ANSWER_TYPE = "number"\nANSWER = "123k"', biz101, "2026-08-24", cal)
        self.assertFalse(bad_res.ok)
        self.assertEqual(bad_res.error_type, "format_error")

        timeout_res = run_python_code(
            "import time\ntime.sleep(3)\nANSWER_TYPE='number'\nANSWER=1", biz101, "2026-08-24", cal, timeout_sec=1
        )
        self.assertFalse(timeout_res.ok)
        self.assertEqual(timeout_res.error_type, "timeout")

        # exit() / sys.exit(0) after setting ANSWER_TYPE/ANSWER must not cause missing_result
        exit_res = run_python_code(
            "ANSWER_TYPE = 'number'\nANSWER = 42\nexit()\n", biz101, "2026-08-24", cal, timeout_sec=10
        )
        self.assertTrue(exit_res.ok, msg=exit_res.stderr)
        self.assertEqual(exit_res.record, {"type": "number", "answer": 42})

        sys_exit_res = run_python_code(
            "import sys\nANSWER_TYPE = 'number'\nANSWER = 7\nsys.exit(0)\n", biz101, "2026-08-24", cal, timeout_sec=10
        )
        self.assertTrue(sys_exit_res.ok, msg=sys_exit_res.stderr)
        self.assertEqual(sys_exit_res.record, {"type": "number", "answer": 7})

        # Unclosed ```python fence or stray backtick fence must extract clean Python
        unclosed = "Giải thích:\n```python\nANSWER_TYPE = 'number'\nANSWER = 99\n"
        extracted = extract_python_code(unclosed)
        self.assertIsNotNone(extracted)
        self.assertNotIn("```", extracted)
        self.assertIn("ANSWER = 99", extracted)

    def test_runner_guards_injected_env_vars(self):
        biz101 = REPO_ROOT / "data/train/data/biz_101"
        cal = REPO_ROOT / "data/train/calendar.csv"
        if not biz101.exists():
            self.skipTest("data/ not present")

        # Overwriting BIZ_DIR / CLEAN_FILES / CALENDAR_PATH / AS_OF_DATE with bogus paths/values must be ignored
        code_overwrite = """
import csv
from pathlib import Path
BIZ_DIR = Path("data/biz_101")
CLEAN_FILES = [Path("fake_file.csv")]
CALENDAR_PATH = Path("calendar.csv")
AS_OF_DATE = "2020-01-01"

with (BIZ_DIR / "ban_hang.csv").open("r", encoding="utf-8-sig", newline="") as f:
    n_rows = len(list(csv.DictReader(f)))
cal_ok = CALENDAR_PATH.is_file()
cf_ok = len(CLEAN_FILES) > 0 and all(p.is_file() for p in CLEAN_FILES)
ANSWER_TYPE = "list"
ANSWER = [n_rows > 0, cal_ok, cf_ok, AS_OF_DATE]
"""
        res = run_python_code(code_overwrite, biz101, "2026-08-24", cal, timeout_sec=10)
        self.assertTrue(res.ok, msg=res.stderr)
        self.assertEqual(res.record, {"type": "list", "answer": [True, True, True, "2026-08-24"]})

        # Casting AS_OF_DATE to datetime must still work normally
        code_cast = """
import datetime as dt
AS_OF_DATE = dt.datetime.strptime(AS_OF_DATE, "%Y-%m-%d")
ANSWER_TYPE = "date"
ANSWER = AS_OF_DATE.strftime("%Y-%m-%d")
"""
        cast_res = run_python_code(code_cast, biz101, "2026-08-24", cal, timeout_sec=10)
        self.assertTrue(cast_res.ok, msg=cast_res.stderr)
        self.assertEqual(cast_res.record, {"type": "date", "answer": "2026-08-24"})

    def test_canonical_voting_and_adaptive_policy(self):
        cands = [
            {"type": "number", "answer": 500000},
            {"type": "number", "answer": 500000.0},
            {"type": "number", "answer": 500000},
            {"type": "number", "answer": 490000},
            {"type": "abstain"},
        ]
        chosen, meta = vote_candidates(cands, min_agreement=3)
        self.assertEqual(chosen["type"], "number")
        self.assertEqual(float(chosen["answer"]), 500000.0)
        self.assertEqual(meta["votes"], 3)

        chosen_low, _ = vote_candidates(cands, min_agreement=4)
        self.assertEqual(chosen_low, {"type": "abstain"})

        cfg = AdaptiveVotingConfig()
        self.assertEqual(decide_voting_plan("chatbot", thorough=False, needed_repair=False, config=cfg), (1, 1))
        self.assertEqual(decide_voting_plan("chatbot", thorough=False, needed_repair=True, config=cfg), (3, 2))
        self.assertEqual(decide_voting_plan("chatbot", thorough=True, needed_repair=False, config=cfg), (3, 2))
        self.assertEqual(decide_voting_plan("benchmark", config=cfg), (5, 3))


if __name__ == "__main__":
    unittest.main()
