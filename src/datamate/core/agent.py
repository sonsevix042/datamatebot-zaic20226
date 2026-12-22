"""DataMate Agent: Benchmark Mode (prefix-cached grouped eval) + Chatbot Mode (LoRA hot-swap & adaptive voting)."""

from __future__ import annotations

import inspect
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..chatbot.chart_helper import extract_or_build_chart
from ..chatbot.conversation import ConversationManager, ConversationTurn
from .hygiene import assert_safe_for_external_api
from .llm_provider import LLMBackend
from .prompts import (
    build_chatbot_code_messages,
    build_messages,
    build_repair_message,
    build_synthesizer_messages,
    extract_python_code,
    strip_thinking_tags,
)
from .rulebook import RulebookIndex
from .runner import ExecutionResult, run_python_code
from .schema_profiler import format_schema_card_md, profile_business
from .voting import AdaptiveVotingConfig, decide_voting_plan, vote_candidates


def _call_backend_generate(
    backend: LLMBackend,
    messages_batch: List[List[Dict[str, str]]],
    n: int = 1,
    temperature: float = 0.0,
    max_new_tokens: int = 768,
    use_lora: bool = True,
) -> List[List[str]]:
    """Call backend.generate, passing `use_lora` when supported (backward-compatible with simple mocks)."""
    try:
        sig = inspect.signature(backend.generate)
        if "use_lora" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            return backend.generate(
                messages_batch,
                n=n,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                use_lora=use_lora,
            )
    except (TypeError, ValueError):
        pass
    return backend.generate(
        messages_batch,
        n=n,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
    )


def _deterministic_vietnamese_fallback(record: Optional[Dict[str, Any]]) -> str:
    if not record:
        return "Không thực thi được phân tích trên dữ liệu hiện tại."
    rtype = record.get("type")
    ans = record.get("answer")
    if rtype == "abstain":
        return "Mình chưa đủ chắc chắn để đưa ra kết quả cho câu hỏi này."
    if rtype == "unanswerable":
        return f"Dữ liệu hiện tại chưa đủ để trả lời ({record.get('reason', 'thiếu thông tin')})."
    if rtype == "number" and isinstance(ans, (int, float)):
        txt = f"{int(ans):,}".replace(",", ".") if float(ans).is_integer() else f"{ans:,.2f}"
        return f"Kết quả tính toán từ dữ liệu là **{txt}**."
    if rtype == "percent":
        return f"Kết quả là **{ans}%**."
    if rtype == "table" and isinstance(ans, dict):
        return f"Đã tổng hợp bảng kết quả gồm **{len(ans.get('rows', []))} dòng**."
    return f"Kết quả tính toán: **{ans}**."


class DataMateAgent:
    """Orchestrates prompt construction, sandbox execution, self-repair, adaptive voting, and synthesis."""

    def __init__(
        self,
        backend: LLMBackend,
        exec_timeout_sec: int = 30,
        max_memory_mb: int = 2048,
        max_new_tokens: int = 3072,
        repair_max_new_tokens: int = 1536,
        max_schema_chars: int = 7000,
        voting_config: Optional[AdaptiveVotingConfig] = None,
    ) -> None:
        self.backend = backend
        self.exec_timeout_sec = exec_timeout_sec
        self.max_memory_mb = max_memory_mb
        self.max_new_tokens = max_new_tokens
        self.repair_max_new_tokens = min(int(repair_max_new_tokens), int(max_new_tokens))
        self.max_schema_chars = max_schema_chars
        self.voting_config = voting_config or AdaptiveVotingConfig()

    def _run_with_repair(
        self,
        initial_msgs: List[Dict[str, str]],
        raw_response: str,
        biz_dir: Path,
        as_of_date: str,
        calendar_path: Optional[Path] = None,
        max_repair: int = 2,
    ) -> Dict[str, Any]:
        msgs = list(initial_msgs)
        resp = raw_response
        last_exec: Optional[ExecutionResult] = None
        turns = 0

        for attempt in range(max_repair + 1):
            turns += 1
            code = extract_python_code(resp)
            if not code:
                err = "Không tìm thấy khối ```python hợp lệ trong câu trả lời."
                last_exec = ExecutionResult(False, None, "", err, "no_code", 0.0)
            else:
                last_exec = run_python_code(
                    code=code,
                    biz_dir=biz_dir,
                    as_of_date=as_of_date,
                    calendar_path=calendar_path,
                    timeout_sec=self.exec_timeout_sec,
                    max_memory_mb=self.max_memory_mb,
                )
                if last_exec.ok and last_exec.record is not None:
                    return {
                        "ok": True,
                        "record": last_exec.record,
                        "code": code,
                        "turns": turns,
                        "error_type": "ok",
                        "stdout": last_exec.stdout,
                        "stderr": last_exec.stderr,
                        "chart_spec": last_exec.chart_spec,
                        "chart_png_bytes": last_exec.chart_png_bytes,
                        "clarification": last_exec.clarification,
                        "elapsed_sec": last_exec.elapsed_sec,
                    }

            if attempt < max_repair:
                # Sliding-window repair: keep only initial_msgs + latest failed code/error
                # so context does not grow unboundedly across attempts and prefix cache hits stay high.
                compact_resp = f"```python\n{code}\n```" if code else (resp or "")[-1200:]
                repair_msgs = list(initial_msgs) + [
                    {"role": "assistant", "content": compact_resp},
                    build_repair_message(
                        last_exec.stderr if last_exec else "Error",
                        last_exec.stdout if last_exec else "",
                    ),
                ]
                try:
                    resp = _call_backend_generate(
                        self.backend,
                        [repair_msgs],
                        n=1,
                        temperature=0.0,
                        max_new_tokens=self.repair_max_new_tokens,
                        use_lora=True,
                    )[0][0]
                except Exception as exc:
                    last_exec = ExecutionResult(
                        False,
                        None,
                        last_exec.stdout if last_exec else "",
                        f"Repair backend error: {exc}",
                        "backend_error",
                        0.0,
                    )
                    break

        return {
            "ok": False,
            "record": {"type": "abstain"},
            "code": extract_python_code(resp) or "",
            "turns": turns,
            "error_type": last_exec.error_type if last_exec else "unknown",
            "stdout": last_exec.stdout if last_exec else "",
            "stderr": last_exec.stderr if last_exec else "",
            "chart_spec": None,
            "chart_png_bytes": None,
            "clarification": None,
            "elapsed_sec": last_exec.elapsed_sec if last_exec else 0.0,
        }

    def _run_batch_with_repair(
        self,
        chunk: List[Dict[str, Any]],
        msgs_batch: List[List[Dict[str, str]]],
        generations: List[List[str]],
        biz_dir: Path,
        calendar_path: Optional[Path] = None,
        max_repair: int = 2,
    ) -> List[List[Dict[str, Any]]]:
        """Run sandbox execution and batched self-repair across an entire chunk (maximizes vLLM throughput)."""
        jobs: List[Dict[str, Any]] = []
        for q_idx, (q, init_msgs, raw_list) in enumerate(zip(chunk, msgs_batch, generations)):
            for raw in raw_list:
                jobs.append(
                    {
                        "q_idx": q_idx,
                        "as_of_date": q["as_of_date"],
                        "initial_msgs": init_msgs,
                        "resp": raw,
                        "code": "",
                        "turns": 0,
                        "last_exec": None,
                        "done": False,
                        "result": None,
                    }
                )

        for attempt in range(max_repair + 1):
            for j in jobs:
                if j["done"]:
                    continue
                j["turns"] += 1
                code = extract_python_code(j["resp"])
                j["code"] = code or ""
                if not code:
                    err = "Không tìm thấy khối ```python hợp lệ trong câu trả lời."
                    j["last_exec"] = ExecutionResult(False, None, "", err, "no_code", 0.0)
                else:
                    ex = run_python_code(
                        code=code,
                        biz_dir=biz_dir,
                        as_of_date=j["as_of_date"],
                        calendar_path=calendar_path,
                        timeout_sec=self.exec_timeout_sec,
                        max_memory_mb=self.max_memory_mb,
                    )
                    j["last_exec"] = ex
                    if ex.ok and ex.record is not None:
                        j["done"] = True
                        j["result"] = {
                            "ok": True,
                            "record": ex.record,
                            "code": code,
                            "turns": j["turns"],
                            "error_type": "ok",
                            "stdout": ex.stdout,
                            "stderr": ex.stderr,
                            "chart_spec": ex.chart_spec,
                            "chart_png_bytes": ex.chart_png_bytes,
                            "clarification": ex.clarification,
                            "elapsed_sec": ex.elapsed_sec,
                        }

            failed = [j for j in jobs if not j["done"]]
            if not failed or attempt >= max_repair:
                break

            repair_msgs_batch: List[List[Dict[str, str]]] = []
            for j in failed:
                compact_resp = f"```python\n{j['code']}\n```" if j["code"] else (j["resp"] or "")[-1200:]
                ex = j["last_exec"]
                repair_msgs_batch.append(
                    list(j["initial_msgs"])
                    + [
                        {"role": "assistant", "content": compact_resp},
                        build_repair_message(ex.stderr if ex else "Error", ex.stdout if ex else ""),
                    ]
                )
            try:
                repaired = _call_backend_generate(
                    self.backend,
                    repair_msgs_batch,
                    n=1,
                    temperature=0.0,
                    max_new_tokens=self.repair_max_new_tokens,
                    use_lora=True,
                )
            except Exception as exc:
                for j in failed:
                    ex = j["last_exec"]
                    j["last_exec"] = ExecutionResult(
                        False,
                        None,
                        ex.stdout if ex else "",
                        f"Repair backend error: {exc}",
                        "backend_error",
                        0.0,
                    )
                break

            for j, rep_list in zip(failed, repaired):
                j["resp"] = rep_list[0] if rep_list else ""

        grouped: List[List[Dict[str, Any]]] = [[] for _ in range(len(chunk))]
        for j in jobs:
            if j["result"] is not None:
                grouped[j["q_idx"]].append(j["result"])
            else:
                ex = j["last_exec"]
                grouped[j["q_idx"]].append(
                    {
                        "ok": False,
                        "record": {"type": "abstain"},
                        "code": extract_python_code(j["resp"]) or "",
                        "turns": j["turns"],
                        "error_type": ex.error_type if ex else "unknown",
                        "stdout": ex.stdout if ex else "",
                        "stderr": ex.stderr if ex else "",
                        "chart_spec": None,
                        "chart_png_bytes": None,
                        "clarification": None,
                        "elapsed_sec": ex.elapsed_sec if ex else 0.0,
                    }
                )
        return grouped

    # ------------------------------------------------------------------
    # Benchmark Mode (Prefix-Cached, Grouped by business_id)
    # ------------------------------------------------------------------
    def solve_split_grouped(
        self,
        questions: List[Dict[str, Any]],
        data_dir: Path,
        rulebook_path: Path,
        calendar_path: Path,
        output_jsonl: Path,
        profiles_dir: Optional[Path] = None,
        n_samples: int = 1,
        temperature: float = 0.0,
        min_agreement: int = 1,
        max_repair: int = 2,
        batch_size: int = 16,
        resume: bool = True,
    ) -> List[Dict[str, Any]]:
        """Solve questions grouped by business_id using v2 prefix-cache layout."""
        output_jsonl = Path(output_jsonl)
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)

        done_ids = set()
        results: List[Dict[str, Any]] = []
        if resume and output_jsonl.exists():
            with output_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        obj = json.loads(line)
                        done_ids.add(obj["id"])
                        results.append(obj)

        pending = [q for q in questions if q["id"] not in done_ids]
        if not pending:
            return results

        rb = RulebookIndex.from_file(rulebook_path)
        general_rules = rb.get_general_rules(include_format_spec=True)

        by_biz: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for q in pending:
            by_biz[q["business_id"]].append(q)

        with output_jsonl.open("a", encoding="utf-8") as out_f:
            for biz_id in sorted(by_biz.keys()):
                biz_dir = Path(data_dir) / biz_id
                schema_card = self._load_or_build_schema_card(biz_dir, profiles_dir)
                readme_text = (
                    (biz_dir / "README.md").read_text(encoding="utf-8")
                    if (biz_dir / "README.md").exists()
                    else ""
                )
                industry_rules = rb.get_business_industry_rules(readme_text, schema_card)

                biz_qs = by_biz[biz_id]
                for start in range(0, len(biz_qs), batch_size):
                    chunk = biz_qs[start : start + batch_size]
                    msgs_batch = [
                        build_messages(
                            question=q["question"],
                            as_of_date=q["as_of_date"],
                            schema_card=schema_card,
                            general_rules=general_rules,
                            industry_rules=industry_rules,
                        )
                        for q in chunk
                    ]
                    generations = _call_backend_generate(
                        self.backend,
                        msgs_batch,
                        n=n_samples,
                        temperature=temperature if n_samples > 1 else 0.0,
                        max_new_tokens=self.max_new_tokens,
                        use_lora=True,
                    )

                    batch_trajectories = self._run_batch_with_repair(
                        chunk=chunk,
                        msgs_batch=msgs_batch,
                        generations=generations,
                        biz_dir=biz_dir,
                        calendar_path=calendar_path,
                        max_repair=max_repair,
                    )

                    for q, trajectories in zip(chunk, batch_trajectories):
                        cand_records = [t["record"] for t in trajectories if t["ok"]]
                        if n_samples == 1:
                            chosen = cand_records[0] if cand_records else {"type": "abstain"}
                            vote_meta = {"votes": 1 if cand_records else 0, "valid_total": len(cand_records)}
                            rep_traj = trajectories[0] if trajectories else {}
                        else:
                            chosen, vote_meta = vote_candidates(cand_records, min_agreement=min_agreement)
                            rep_traj = next((t for t in trajectories if t["ok"] and t["record"] == chosen), None)
                            if rep_traj is None and trajectories:
                                rep_traj = trajectories[0]

                        out_row = {
                            "id": q["id"],
                            **chosen,
                            "_meta": {
                                "business_id": biz_id,
                                **vote_meta,
                                "turns": rep_traj.get("turns", 1) if rep_traj else 0,
                                "error_type": rep_traj.get("error_type", "unknown") if rep_traj else "unknown",
                                "stderr": str(rep_traj.get("stderr", ""))[-800:] if rep_traj else "",
                                "code": rep_traj.get("code", "") if rep_traj else "",
                            },
                        }
                        out_f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                        out_f.flush()
                        results.append(out_row)

        return results

    # ------------------------------------------------------------------
    # Chatbot Mode (Zero-README + Adaptive Voting + LoRA Hot-Swapping)
    # ------------------------------------------------------------------
    def answer_turn(
        self,
        question: str,
        biz_dir: Path,
        as_of_date: str,
        conversation: Optional[ConversationManager] = None,
        thorough: bool = False,
        max_repair: int = 2,
        calendar_path: Optional[Path] = None,
        schema_card: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute one interactive chatbot turn with Adaptive Voting and 2-tier LoRA hot-swapping."""
        t0 = time.perf_counter()
        biz_dir = Path(biz_dir)

        if getattr(self.backend, "is_external_third_party", False):
            assert_safe_for_external_api(biz_dir)

        if schema_card is None:
            schema_card = format_schema_card_md(profile_business(biz_dir), max_chars=self.max_schema_chars)

        effective_question = (
            conversation.resolve_question_with_clarification(question)
            if conversation is not None
            else question
        )
        history_summary = conversation.build_history_summary() if conversation is not None else ""

        msgs = build_chatbot_code_messages(
            question=effective_question,
            as_of_date=as_of_date,
            schema_card=schema_card,
            history_summary=history_summary,
        )

        # Step 1 (Tầng 1 - Analyst LoRA ON)
        init_n, init_min_agree = decide_voting_plan("chatbot", thorough=thorough, needed_repair=False, config=self.voting_config)
        init_temp = 0.6 if init_n > 1 else 0.0
        raw_list = _call_backend_generate(
            self.backend,
            [msgs],
            n=init_n,
            temperature=init_temp,
            max_new_tokens=self.max_new_tokens,
            use_lora=True,
        )[0]

        trajectories = [
            self._run_with_repair(
                initial_msgs=msgs,
                raw_response=raw,
                biz_dir=biz_dir,
                as_of_date=as_of_date,
                calendar_path=calendar_path,
                max_repair=max_repair,
            )
            for raw in raw_list
        ]

        # Early return if clarification requested
        clar_traj = next((t for t in trajectories if t.get("clarification")), None)
        if clar_traj is not None:
            clar_text = str(clar_traj["clarification"])
            if conversation is not None:
                conversation.add_turn(
                    ConversationTurn(
                        question=effective_question,
                        as_of_date=as_of_date,
                        answer_text=clar_text,
                        record=clar_traj.get("record"),
                        code=clar_traj.get("code", ""),
                        clarification=clar_text,
                    )
                )
            return {
                "answer_text": clar_text,
                "record": clar_traj.get("record"),
                "code": clar_traj.get("code", ""),
                "stdout": clar_traj.get("stdout", ""),
                "stderr": clar_traj.get("stderr", ""),
                "turns": clar_traj.get("turns", 1),
                "voting_meta": {"votes": 1, "valid_total": 1, "mode": "clarification"},
                "chart_spec": None,
                "chart_png_bytes": None,
                "clarification": clar_text,
                "used_adaptive_escalation": False,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

        used_adaptive = False
        needed_repair = any((t.get("turns", 1) > 1 or not t.get("ok")) for t in trajectories)
        target_n, min_agree = decide_voting_plan(
            "chatbot", thorough=thorough, needed_repair=needed_repair, config=self.voting_config
        )

        if target_n > len(trajectories):
            used_adaptive = True
            extra_n = target_n - len(trajectories)
            extra_raws = _call_backend_generate(
                self.backend,
                [msgs],
                n=extra_n,
                temperature=0.6,
                max_new_tokens=self.max_new_tokens,
                use_lora=True,
            )[0]
            for raw in extra_raws:
                trajectories.append(
                    self._run_with_repair(
                        initial_msgs=msgs,
                        raw_response=raw,
                        biz_dir=biz_dir,
                        as_of_date=as_of_date,
                        calendar_path=calendar_path,
                        max_repair=max_repair,
                    )
                )
        else:
            min_agree = init_min_agree

        cand_records = [t["record"] for t in trajectories if t["ok"]]
        if len(trajectories) == 1:
            chosen = cand_records[0] if cand_records else {"type": "abstain"}
            voting_meta = {"votes": 1 if cand_records else 0, "valid_total": len(cand_records)}
            rep_traj = trajectories[0]
        else:
            chosen, voting_meta = vote_candidates(cand_records, min_agreement=min_agree)
            rep_traj = next((t for t in trajectories if t["ok"] and t["record"] == chosen), None)
            if rep_traj is None:
                rep_traj = next((t for t in trajectories if t["ok"]), trajectories[0])

        chart_spec = extract_or_build_chart(
            question=effective_question,
            record=chosen,
            sandbox_chart_spec=rep_traj.get("chart_spec"),
        )
        chart_png = rep_traj.get("chart_png_bytes")

        # Step 2 (Tầng 2 - Response Synthesizer, LoRA OFF)
        synth_msgs = build_synthesizer_messages(
            question=effective_question,
            as_of_date=as_of_date,
            code=rep_traj.get("code", ""),
            exec_record=chosen,
            stdout=rep_traj.get("stdout", ""),
            has_chart=bool(chart_spec or chart_png),
            history_summary=history_summary,
        )
        try:
            synth_raw = _call_backend_generate(
                self.backend,
                [synth_msgs],
                n=1,
                temperature=0.3,
                max_new_tokens=self.max_new_tokens,
                use_lora=False,
            )[0][0]
            answer_text = strip_thinking_tags(synth_raw).strip()
        except Exception:
            answer_text = ""
        if not answer_text:
            answer_text = _deterministic_vietnamese_fallback(chosen)

        if conversation is not None:
            conversation.add_turn(
                ConversationTurn(
                    question=effective_question,
                    as_of_date=as_of_date,
                    answer_text=answer_text,
                    record=chosen,
                    code=rep_traj.get("code", ""),
                    clarification=None,
                )
            )

        return {
            "answer_text": answer_text,
            "record": chosen,
            "code": rep_traj.get("code", ""),
            "stdout": rep_traj.get("stdout", ""),
            "stderr": rep_traj.get("stderr", ""),
            "turns": rep_traj.get("turns", 1),
            "voting_meta": voting_meta,
            "chart_spec": chart_spec,
            "chart_png_bytes": chart_png,
            "clarification": None,
            "used_adaptive_escalation": used_adaptive,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    def _load_or_build_schema_card(self, biz_dir: Path, profiles_dir: Optional[Path]) -> str:
        if profiles_dir is not None:
            md_path = Path(profiles_dir) / f"{biz_dir.name}.md"
            if md_path.exists():
                return md_path.read_text(encoding="utf-8")
        return format_schema_card_md(profile_business(biz_dir), max_chars=self.max_schema_chars)
