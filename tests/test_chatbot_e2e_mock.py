import json
import tempfile
import unittest
from pathlib import Path

from datamate.chatbot.conversation import ConversationManager
from datamate.core.agent import DataMateAgent
from datamate.core.llm_provider import MockLLMProvider, OpenAICompatibleAPIProvider
from datamate.core.prompts import GENERAL_RULES_HEADER

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestChatbotAndBenchmarkE2EMock(unittest.TestCase):
    def test_benchmark_mode_grouped_prefix_cache_and_repair(self):
        data_dir = REPO_ROOT / "data/train/data"
        rb_path = REPO_ROOT / "data/train/rulebook.md"
        cal_path = REPO_ROOT / "data/train/calendar.csv"
        if not data_dir.exists():
            self.skipTest("data/ not present")

        captured_sys = []

        def handler(msgs, n, temp, use_lora):
            captured_sys.append(msgs[0]["content"])
            # First call fails -> triggers self-repair on turn 2
            if len(msgs) == 2:
                return ["```python\nraise KeyError('bad_col')\n```"]
            return [
                "```python\nimport csv\nwith CLEAN_FILES[0].open('r', encoding='utf-8-sig') as f:\n    rows = list(csv.DictReader(f))\nANSWER_TYPE = 'number'\nANSWER = len(rows)\n```"
            ]

        backend = MockLLMProvider(handler=handler)
        agent = DataMateAgent(backend=backend, exec_timeout_sec=10)
        qs = [
            {"id": "t1", "business_id": "biz_101", "as_of_date": "2026-08-24", "question": "Có bao nhiêu dòng?"},
            {"id": "t2", "business_id": "biz_114", "as_of_date": "2026-08-24", "question": "Có bao nhiêu dòng?"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "preds.jsonl"
            res = agent.solve_split_grouped(
                questions=qs,
                data_dir=data_dir,
                rulebook_path=rb_path,
                calendar_path=cal_path,
                output_jsonl=out,
                profiles_dir=REPO_ROOT / "artifacts/profiles/train",
                n_samples=1,
                max_repair=2,
                resume=False,
            )
            self.assertEqual(len(res), 2)
            self.assertTrue(all(r["type"] == "number" and r["answer"] > 0 for r in res))
            self.assertTrue(all(r["_meta"]["turns"] == 2 for r in res))
            # Prefix cache check: system message with general rules is identical across different shops
            self.assertIn(GENERAL_RULES_HEADER, captured_sys[0])
            self.assertEqual(captured_sys[0], captured_sys[2])

    def test_chatbot_mode_demo_hot_swap_multiturn_chart_and_adaptive_voting(self):
        cafe_dir = REPO_ROOT / "demo_data/cafe_saigon_demo"
        minimart_dir = REPO_ROOT / "demo_data/minimart_hanoi_demo"
        if not (cafe_dir.exists() and minimart_dir.exists()):
            self.skipTest("demo_data not generated yet")

        # 1) Turn 1: adaptive voting triggered because first attempt fails -> repairs -> escalates n=3
        #    Plus LoRA hot-swap: Tầng 1 uses use_lora=True, Tầng 2 uses use_lora=False
        backend = MockLLMProvider(fail_first_code_attempts=1)
        agent = DataMateAgent(backend=backend, exec_timeout_sec=10)
        conv = ConversationManager()

        r1 = agent.answer_turn(
            question="Vẽ biểu đồ doanh thu theo tháng của quán?",
            biz_dir=cafe_dir,
            as_of_date="2026-08-31",
            conversation=conv,
            thorough=False,
            max_repair=2,
        )
        self.assertEqual(r1["record"]["type"], "table")
        self.assertTrue(r1["used_adaptive_escalation"])
        self.assertIsNotNone(r1["chart_spec"])
        self.assertIn("data", r1["chart_spec"])
        self.assertGreater(len(r1["answer_text"]), 10)
        # Last backend call must be Synthesizer with use_lora=False
        self.assertTrue(backend.call_history[0]["use_lora"])
        self.assertFalse(backend.call_history[-1]["use_lora"])
        self.assertEqual(len(conv.turns), 1)

        # 2) Turn 2: multi-turn follow-up on SQLite demo
        r2 = agent.answer_turn(
            question="Tổng doanh thu của minimart là bao nhiêu?",
            biz_dir=minimart_dir,
            as_of_date="2026-08-31",
            conversation=conv,
            thorough=False,
        )
        self.assertEqual(r2["record"]["type"], "number")
        self.assertGreater(r2["record"]["answer"], 0)
        self.assertEqual(len(conv.turns), 2)

        # 3) Interactive clarification flow
        r3 = agent.answer_turn(
            question="Doanh thu trước hay sau giảm giá? (câu hỏi mơ hồ)",
            biz_dir=cafe_dir,
            as_of_date="2026-08-31",
            conversation=conv,
        )
        self.assertIsNotNone(r3["clarification"])
        self.assertIsNotNone(conv.pending_clarification)

    def test_external_api_provider_blocks_competition_data(self):
        comp_biz = REPO_ROOT / "data/train/data/biz_101"
        if not comp_biz.exists():
            self.skipTest("data/ not present")

        ext_backend = OpenAICompatibleAPIProvider(
            base_url="https://api.example.com/v1",
            api_key="dummy",
            lora_model_name="gpt-4o-mini",
            is_external_third_party=True,
        )
        agent = DataMateAgent(backend=ext_backend)
        with self.assertRaises(PermissionError):
            agent.answer_turn("Doanh thu hôm nay?", biz_dir=comp_biz, as_of_date="2026-08-24")

    def test_sliding_window_repair_does_not_grow_context_and_catches_backend_error(self):
        cafe_dir = REPO_ROOT / "demo_data/cafe_saigon_demo"
        if not cafe_dir.exists():
            self.skipTest("demo_data not generated yet")

        seen_msg_lens = []

        def failing_handler(msgs, n, temp, use_lora):
            seen_msg_lens.append(len(msgs))
            return ["```python\nraise ValueError('still failing')\n```"]

        agent = DataMateAgent(backend=MockLLMProvider(handler=failing_handler), exec_timeout_sec=10)
        res = agent._run_with_repair(
            initial_msgs=[{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
            raw_response="```python\nraise ValueError('fail 1')\n```",
            biz_dir=cafe_dir,
            as_of_date="2026-08-31",
            max_repair=2,
        )
        self.assertFalse(res["ok"])
        # Sliding window: both repair calls must have length 4 (sys, user, latest_assistant, latest_err)
        self.assertEqual(seen_msg_lens, [4, 4])

        def crash_handler(msgs, n, temp, use_lora):
            raise RuntimeError("VLLMValidationError simulated")

        agent_crash = DataMateAgent(backend=MockLLMProvider(handler=crash_handler), exec_timeout_sec=10)
        res_crash = agent_crash._run_with_repair(
            initial_msgs=[{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}],
            raw_response="```python\nraise ValueError('fail 1')\n```",
            biz_dir=cafe_dir,
            as_of_date="2026-08-31",
            max_repair=2,
        )
        self.assertFalse(res_crash["ok"])
        self.assertEqual(res_crash["error_type"], "backend_error")
        self.assertEqual(res_crash["record"], {"type": "abstain"})

    def test_batched_self_repair_calls_backend_once_per_chunk(self):
        data_dir = REPO_ROOT / "data/train/data"
        rb_path = REPO_ROOT / "data/train/rulebook.md"
        cal_path = REPO_ROOT / "data/train/calendar.csv"
        if not data_dir.exists():
            self.skipTest("data/ not present")

        def handler(msgs, n, temp, use_lora):
            if len(msgs) == 2:
                return ["```python\nraise KeyError('bad_col')\n```"]
            return ["```python\nANSWER_TYPE = 'number'\nANSWER = 123\n```"]

        backend = MockLLMProvider(handler=handler)
        agent = DataMateAgent(backend=backend, exec_timeout_sec=10, max_new_tokens=3072, repair_max_new_tokens=1536)
        qs = [
            {"id": f"b{i}", "business_id": "biz_101", "as_of_date": "2026-08-24", "question": f"Câu hỏi {i}"}
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "batched.jsonl"
            res = agent.solve_split_grouped(
                questions=qs,
                data_dir=data_dir,
                rulebook_path=rb_path,
                calendar_path=cal_path,
                output_jsonl=out,
                profiles_dir=REPO_ROOT / "artifacts/profiles/train",
                n_samples=1,
                max_repair=2,
                batch_size=16,
                resume=False,
            )
            self.assertEqual(len(res), 4)
            self.assertTrue(all(r["answer"] == 123 and r["_meta"]["turns"] == 2 for r in res))
            # Exactly 2 backend calls total: 1 initial batch of 4 + 1 repair batch of 4 (NOT 4 sequential 1/1 calls)
            self.assertEqual(len(backend.call_history), 2)
            self.assertEqual(backend.call_history[0]["num_messages"], 4)
            self.assertEqual(backend.call_history[0]["max_new_tokens"], 3072)
            self.assertEqual(backend.call_history[1]["num_messages"], 4)
            self.assertEqual(backend.call_history[1]["max_new_tokens"], 1536)


if __name__ == "__main__":
    unittest.main()
