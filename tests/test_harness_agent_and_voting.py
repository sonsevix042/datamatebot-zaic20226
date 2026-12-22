"""End-to-end mock tests for agent_loop, align, voting_scheduler, RunStore resume, and disagreement audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from datamate.harness.agent_loop import TokenCounter, run_attempt
from datamate.harness.align import align_business_labels
from datamate.harness.kernel import PersistentKernel
from datamate.harness.llm_client import ChatResponse, MockToolLLMClient, ToolCall
from datamate.harness.voting_scheduler import (
    AnytimeVotingScheduler,
    RunStore,
    SchedulerConfig,
    select_final_answer,
    should_early_stop,
)
from scripts.audit_disagreements import build_disagreement_report


def test_agent_loop_length_resume_and_compact(tmp_path: Path) -> None:
    pq_dir = tmp_path / "pq"
    pq_dir.mkdir()
    pd.DataFrame({"x": [10, 20, 30]}).to_parquet(pq_dir / "items.parquet", index=False)

    mock = MockToolLLMClient(
        scripted=[
            # Turn 1: cut off by length with no tool call -> triggers LENGTH_PROMPT
            ChatResponse(content="Đang tính...", tool_calls=[], finish_reason="length", prompt_tokens=100, completion_tokens=50),
            # Turn 2: calls python
            ChatResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="python", arguments={"code": "total = int(items['x'].sum())\ntotal"})],
                finish_reason="tool_calls",
                prompt_tokens=150,
                completion_tokens=25,
                cached_tokens=100,
            ),
            # Turn 3: text only without submit_answer -> triggers CONTINUE_PROMPT
            ChatResponse(content="Tổng là 60.", tool_calls=[], finish_reason="stop", prompt_tokens=180, completion_tokens=10),
            # Turn 4: calls compact summary (because compact_trigger_tokens is set low after turn 3)
            ChatResponse(content="Đã tính total=60 trong kernel.", tool_calls=[], finish_reason="stop", prompt_tokens=200, completion_tokens=15),
            # Turn 5: submits answer
            ChatResponse(
                content="",
                tool_calls=[ToolCall(id="c2", name="submit_answer", arguments={"type": "number", "answer": 60})],
                finish_reason="tool_calls",
                prompt_tokens=120,
                completion_tokens=15,
                cached_tokens=90,
            ),
        ]
    )

    with PersistentKernel(parquet_dir=pq_dir, as_of_date="2025-05-01", engine="pandas") as kernel:
        res = run_attempt(
            client=mock,
            kernel=kernel,
            rulebook_text="# Rulebook",
            biz_readme="Shop demo",
            catalog_md="# Catalog",
            question_rec={"id": "q1", "business_id": "b1", "as_of_date": "2025-05-01", "question": "Tổng x?"},
            attempt_idx=0,
            engine="pandas",
            compact_trigger_tokens=1100,  # triggers once len(messages) >= 7 after turn 3 continue nudge
            tokenizer=TokenCounter(),
        )

    assert res.ok
    assert res.record == {"type": "number", "answer": 60}
    assert any(t.get("event") == "length_resume" for t in res.trace)
    assert any(t.get("event") == "continue_nudge" for t in res.trace)
    assert any(t.get("event") == "compact" for t in res.trace)
    assert res.cached_tokens == 190


def test_align_early_stop_and_ambiguous(tmp_path: Path) -> None:
    pq_dir = tmp_path / "pq_align"
    pq_dir.mkdir()
    pd.DataFrame(
        {
            "ma_don": ["O1", "O2", "O3", "O4"],
            "ngay": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
            "trang_thai": ["Done", "Done", "Cancel", "PendingReturn"],
            "tien": [100, 200, 150, -50],
        }
    ).to_parquet(pq_dir / "orders.parquet", index=False)
    (pq_dir / "catalog.md").write_text("# Catalog\n", encoding="utf-8")

    # 5 readings: unanimous on Done/Cancel, split 3 vs 2 on PendingReturn -> AMBIGUOUS
    r1 = json.dumps({"orders.trang_thai": {"Done": "hoàn thành", "Cancel": "huỷ", "PendingReturn": "trả hàng"}})
    r2 = json.dumps({"orders.trang_thai": {"Done": "hoàn thành", "Cancel": "huỷ", "PendingReturn": "trả hàng"}})
    r3 = json.dumps({"orders.trang_thai": {"Done": "hoàn thành", "Cancel": "huỷ", "PendingReturn": "đang giao"}})
    mock = MockToolLLMClient(
        scripted=[
            ChatResponse(content=r1),
            ChatResponse(content=r2),
            ChatResponse(content=r3),
            ChatResponse(content=r3),
            ChatResponse(content=r1),
        ]
    )

    out_path = align_business_labels(mock, pq_dir, "## 1. Đơn hàng\n- huỷ, trả hàng\n", readings=5, early_stop=3)
    txt = out_path.read_text(encoding="utf-8")
    assert "Done` -> **hoàn thành**" in txt
    assert "PendingReturn` -> **AMBIGUOUS**" in txt
    assert "Nhắc nhanh Rulebook" in txt


def test_agent_loop_400_compact_recovery_and_default_max_turns(tmp_path: Path) -> None:
    assert SchedulerConfig().max_turns == 16

    pq_dir = tmp_path / "pq_400"
    pq_dir.mkdir()
    pd.DataFrame({"val": [10, 20]}).to_parquet(pq_dir / "t.parquet", index=False)

    call_no = 0

    def _handler(messages: List[Dict[str, Any]], tools: Any, tool_choice: Any, seed: Optional[int], enable_thinking: bool) -> ChatResponse:
        nonlocal call_no
        call_no += 1
        if call_no == 1:
            return ChatResponse(
                content="",
                tool_calls=[ToolCall(id="p1", name="python", arguments={"code": "s = int(t['val'].sum())\ns"})],
                finish_reason="tool_calls",
            )
        if call_no == 2:
            return ChatResponse(
                content="",
                tool_calls=[ToolCall(id="p2", name="python", arguments={"code": "s"})],
                finish_reason="tool_calls",
            )
        if call_no == 3:
            # Simulate vLLM 400 Bad Request context overflow
            raise RuntimeError("Client error '400 Bad Request' maximum context length exceeded")
        if call_no == 4:
            # Compact call with tool_choice='none'
            assert tool_choice == "none"
            return ChatResponse(content="Đã tính s=30 trong kernel.", finish_reason="stop")
        return ChatResponse(
            content="",
            tool_calls=[ToolCall(id="sub", name="submit_answer", arguments={"type": "number", "answer": 30})],
            finish_reason="tool_calls",
        )

    with PersistentKernel(parquet_dir=pq_dir, as_of_date="2026-05-01", engine="pandas") as kernel:
        res = run_attempt(
            client=MockToolLLMClient(handler=_handler),
            kernel=kernel,
            rulebook_text="# Rulebook",
            biz_readme="",
            catalog_md="# Catalog",
            question_rec={"id": "q_400", "business_id": "b1", "as_of_date": "2026-05-01", "question": "Tổng?"},
            attempt_idx=0,
            engine="pandas",
            compact_trigger_tokens=999999,
        )

    assert res.ok
    assert res.record == {"type": "number", "answer": 30}
    assert any(t.get("event") == "compact_on_400" for t in res.trace)


def test_voting_scheduler_resume_and_audit(tmp_path: Path) -> None:
    pq_dir = tmp_path / "b1"
    pq_dir.mkdir()
    pd.DataFrame({"val": [100, 200]}).to_parquet(pq_dir / "sales.parquet", index=False)
    (pq_dir / "catalog.md").write_text("# Catalog b1\n", encoding="utf-8")

    questions = [
        {"id": "q_agree", "business_id": "b1", "as_of_date": "2025-05-01", "question": "A?"},
        {"id": "q_split", "business_id": "b1", "as_of_date": "2025-05-01", "question": "B?"},
    ]

    # Unit checks for stopping & final selection
    assert should_early_stop([{"record": {"type": "number", "answer": 5}}, {"record": {"type": "number", "answer": 5}}])
    assert not should_early_stop([{"record": {"type": "number", "answer": 5}}, {"record": {"type": "number", "answer": 6}}])
    assert select_final_answer([{"record": {"type": "number", "answer": 5}}, {"record": {"type": "number", "answer": 6}}]) == {"type": "abstain"}
    assert select_final_answer([{"record": {"type": "number", "answer": 5}}], lone_max_attempts=2) == {"type": "number", "answer": 5}

    # Pre-seed q_agree v0 in RunStore to test checkpoint resume!
    run_dir = tmp_path / "run1"
    store = RunStore(run_dir)
    store.record_attempt(
        {
            "question_id": "q_agree",
            "business_id": "b1",
            "attempt_idx": 0,
            "engine": "pandas",
            "ok": True,
            "record": {"type": "number", "answer": 300},
            "turns": 1,
            "completion_tokens": 20,
        },
        ordered_qids=["q_agree", "q_split"],
    )

    # Handler distinguishes question id and engine via messages
    def _handler(messages: List[Dict[str, Any]], tools: Any, tool_choice: Any, seed: Optional[int], enable_thinking: bool) -> ChatResponse:
        sys_txt = messages[0]["content"]
        usr_txt = messages[1]["content"]
        is_duck = "DuckDB" in sys_txt
        if "Câu hỏi: A?" in usr_txt:
            ans = 300  # agrees with pre-seeded v0 -> early stops after wave 1!
        else:
            ans = 111 if not is_duck else 222  # Pandas=111 vs DuckDB=222 -> tie -> abstain!
        return ChatResponse(
            content="",
            tool_calls=[ToolCall(id="sub1", name="submit_answer", arguments={"type": "number", "answer": ans})],
            finish_reason="tool_calls",
            prompt_tokens=50,
            completion_tokens=10,
        )

    store_resumed = RunStore(run_dir)
    scheduler = AnytimeVotingScheduler(
        client=MockToolLLMClient(handler=_handler),
        run_store=store_resumed,
        config=SchedulerConfig(max_votes=4, workers=2),
    )
    preds = scheduler.run(
        questions=questions,
        rulebook_text="# Rulebook",
        parquet_dirs_by_biz={"b1": pq_dir},
        readmes_by_biz={"b1": ""},
        catalogs_by_biz={"b1": "# Catalog b1"},
    )

    assert preds["q_agree"] == {"id": "q_agree", "type": "number", "answer": 300}
    assert preds["q_split"] == {"id": "q_split", "type": "abstain"}
    # q_agree stopped after v0 (resumed) + v1 = 2 attempts (skipped v2, v3)
    assert len(store_resumed.get_attempts("q_agree")) == 2
    assert len(store_resumed.get_attempts("q_split")) == 4

    # Disagreement audit should flag q_split and NOT q_agree
    md, stats = build_disagreement_report(store_resumed.attempts_path)
    assert stats["disagreed"] == 1
    assert "q_split" in md
    assert "q_agree" not in md


def test_alignment_prioritizes_status_and_sparse_notes(tmp_path):
    from datamate.harness.align import compute_behavioral_fingerprints

    df = pd.DataFrame({
        "Bill": list("AABCDEFGHI"),
        "Tiến độ": ["Xong", "Xong", "Hủy", "Đang giao", "Xong"] * 2,
        "TT đơn": [f"state {i}" for i in range(10)],
        "Ghi chú": ["khách mang trả"] + [None] * 9,
        "Ghi chú__filled": ["khách mang trả"] * 2 + [None] * 8,
        "Note": ["gói quà", "gọi trước"] * 5,
        "TT": ["10", "20"] * 5,
        "Trạng thái HĐĐT": [None] * 10,
        "Ngày": ["2026-05-10", None] * 5,
        "Ngày__raw": ["10/05", None] * 5,
        "Ngày__filled": ["2026-05-10"] * 10,
        **{f"Kênh {i}": ["A", "B"] * 5 for i in range(7)},
    })
    df.to_parquet(tmp_path / "sales.parquet", index=False)
    candidates = compute_behavioral_fingerprints(tmp_path)
    by_col = {x["column"]: x for x in candidates}
    assert len(by_col) == 6
    assert all(by_col[c]["priority"] for c in ["Tiến độ", "TT đơn", "Ghi chú__filled"])
    assert len(by_col["TT đơn"]["values"]) == 10
    note = by_col["Ghi chú__filled"]["values"][0]
    assert note["line_count"] == 2 and note["order_count"] == 1
    assert not {"Note", "TT", "Ghi chú", "Trạng thái HĐĐT"} & by_col.keys()


def test_alignment_rejects_free_text_and_excludes_repeats(tmp_path):
    from datamate.harness.align import compute_behavioral_fingerprints

    df = pd.DataFrame({
        "Ghi chú": ["Huỷ"] + [f"bọc giấy {i}" for i in range(15)],
        "Note": ["gói quà", "gọi trước"] * 8,
        "Tiến độ": ["xong", "trả hàng"] * 8,
        "TT": ["10", "20"] * 8,
        "__repeat_of_earlier_row": [True] + [False] * 15,
    })
    df.to_parquet(tmp_path / "sales.parquet", index=False)
    candidates = compute_behavioral_fingerprints(tmp_path)
    assert [c["column"] for c in candidates] == ["Tiến độ"]
    assert sum(v["line_count"] for v in candidates[0]["values"]) == 15


def test_table_voting_respects_column_matching_position_and_ordered_lists():
    def table(cols, rows):
        return {"record": {"type": "table", "answer": {"columns": cols, "rows": rows}}}

    rows = [["A", 10, 20], ["B", 40, 50]]
    a = table(["Khách", "Mua", "Nợ"], rows)
    b = table(["Tên", "Doanh thu", "Dư nợ"], rows[::-1])
    c = table(["Khách", "Nợ", "Mua"], [["B", 50, 40], ["A", 20, 10]])
    wrong = table(["Khách", "Nợ", "Mua"], rows)
    assert should_early_stop([a, b]) and should_early_stop([a, c])
    assert select_final_answer([a, b]) == a["record"]
    assert not should_early_stop([a, wrong])
    assert not should_early_stop([a, b, wrong])
    assert select_final_answer([a, wrong]) == {"type": "abstain"}
    lists = [{"record": {"type": "list", "answer": x}} for x in [[10, 20], [20, 10]]]
    assert select_final_answer(lists) == {"type": "abstain"}


def test_ambiguous_labels_and_stale_catalog(tmp_path):
    from datamate.harness.align import compute_behavioral_fingerprints

    pd.DataFrame({
        "TT": ["xong", "huỷ", "đang giao"],
        "Xử lý": ["sửa", "thay", "sửa"],
        "Tình trạng": ["trầy", "cũ", "cũ"],
    }).to_parquet(tmp_path / "items.parquet", index=False)
    cols = compute_behavioral_fingerprints(tmp_path)
    assert [(x["column"], x["priority"]) for x in cols] == [("TT", True)]
    (tmp_path / "catalog.md").write_text("New schema", encoding="utf8")
    (tmp_path / "aligned_catalog.md").write_text("Old schema", encoding="utf8")
    client = MockToolLLMClient(scripted=[ChatResponse(content='{"items.TT":{"xong":"hoàn thành"}}')])
    first = align_business_labels(client, tmp_path, "Rulebook", readings=1)
    assert first.read_text(encoding="utf8").startswith("New schema")
    assert align_business_labels(client, tmp_path, "Rulebook") == first


def test_prompt_controls_present_in_both_engines():
    from datamate.harness.prompts import build_initial_messages

    for engine in ("pandas", "duckdb"):
        content = build_initial_messages("Rules", "Guide", "Data", {}, engine)[0]["content"]
        for word in ("__filled", "ghi chú", "bn/bnh", "đh", "mần", "từng bên", "lần lượt",
                     "nhóm hàng", "chủ quan", "ghi tắt", "mỗi", "hợp đồng", "kỳ", "quá hạn"):
            assert word in content

