"""Pure-Python multi-turn tool-calling agent loop replacing Rust codex-exec."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .kernel import PersistentKernel
from .llm_client import ChatClient, ChatResponse, ToolCall
from .prompts import (
    COMPACT_PROMPT,
    CONTINUE_PROMPT,
    LENGTH_PROMPT,
    TOOL_SCHEMAS,
    build_initial_messages,
)


class TokenCounter:
    """Exact HF tokenizer.json token counter with Vietnamese-aware character fallback."""

    def __init__(self, tokenizer_path: Optional[Path] = None) -> None:
        self._tokenizer = None
        if tokenizer_path and Path(tokenizer_path).is_file():
            try:
                from tokenizers import Tokenizer  # type: ignore

                self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
            except Exception:
                self._tokenizer = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            try:
                return len(self._tokenizer.encode(text).ids)
            except Exception:
                pass
        # Vietnamese + JSON/code averages ~2.5 chars/token
        return max(1, int(len(text) / 2.5))

    def count_messages(self, messages: List[Dict[str, Any]]) -> int:
        total = 0
        for m in messages:
            total += 6 + self.count(str(m.get("content") or ""))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                total += self.count(str(fn.get("name") or "")) + self.count(str(fn.get("arguments") or ""))
        return total

    def truncate(self, text: str, max_tokens: int) -> str:
        if not text or max_tokens <= 0:
            return text
        if self.count(text) <= max_tokens:
            return text
        ratio = max_tokens / max(1, self.count(text))
        char_budget = max(200, int(len(text) * ratio * 0.90))
        for _ in range(4):
            half = max(80, char_budget // 2 - 30)
            if 2 * half >= len(text):
                return text
            omitted = len(text) - 2 * half
            candidate = f"{text[:half]}\n... [truncated {omitted} chars for token budget] ...\n{text[-half:]}"
            if self.count(candidate) <= max_tokens:
                return candidate
            char_budget = int(char_budget * 0.75)
        half = max(60, char_budget // 2)
        return f"{text[:half]}\n... [truncated] ...\n{text[-half:]}"


@dataclass
class AttemptResult:
    question_id: str
    business_id: str
    attempt_idx: int
    engine: str
    ok: bool
    record: Dict[str, Any]
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    elapsed_sec: float = 0.0
    error: str = ""
    trace: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "business_id": self.business_id,
            "attempt_idx": self.attempt_idx,
            "engine": self.engine,
            "ok": self.ok,
            "record": self.record,
            "turns": self.turns,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "error": self.error,
            "trace": self.trace,
        }


def _assistant_msg_from_response(resp: ChatResponse) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
    if resp.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False),
                },
            }
            for tc in resp.tool_calls
        ]
    return msg


def _cache_safe_compact(
    client: ChatClient,
    messages: List[Dict[str, Any]],
    biz_dir: Optional[Path],
) -> tuple[List[Dict[str, Any]], int, int, int]:
    """Summarize middle turns with tool_choice='none' so [system, initial_user, tools] prefix stays cached."""
    if len(messages) <= 4:
        return messages, 0, 0, 0
    probe_msgs = list(messages) + [{"role": "user", "content": COMPACT_PROMPT}]
    resp = client.chat(
        probe_msgs,
        tools=TOOL_SCHEMAS,
        tool_choice="none",
        temperature=0.0,
        max_tokens=1024,
        enable_thinking=False,
        biz_dir=biz_dir,
    )
    summary = (resp.content or "").strip() or "Đã khám phá dữ liệu ở các bước trước; hãy tiếp tục tính toán và nộp đáp án."
    compacted = [
        messages[0],
        messages[1],
        {
            "role": "user",
            "content": (
                "## Tóm tắt trạng thái phiên làm việc trước (sau khi nén ngữ cảnh)\n"
                f"{summary}\n\n"
                "Lưu ý: Các biến đã tạo trong kernel Python/DuckDB vẫn còn nguyên. Hãy tiếp tục bước tiếp theo."
            ),
        },
    ]
    return compacted, resp.prompt_tokens, resp.completion_tokens, resp.cached_tokens


def _handle_tool_call(
    tc: ToolCall,
    kernel: PersistentKernel,
    counter: TokenCounter,
    tool_output_token_limit: int,
) -> tuple[str, Optional[Dict[str, Any]], Dict[str, Any]]:
    if tc.parse_error:
        msg = f"Lỗi parse JSON arguments cho tool `{tc.name}`: {tc.parse_error}. Hãy gọi lại với JSON hợp lệ."
        return msg, None, {"tool": tc.name, "ok": False, "error": msg}

    if tc.name == "python":
        code = str(tc.arguments.get("code") or "")
        if not code.strip():
            msg = "Tham số `code` đang trống. Hãy truyền mã Python cần thực thi."
            return msg, None, {"tool": "python", "ok": False, "error": msg}
        res = kernel.execute(code)
        parts: List[str] = []
        if res.output:
            parts.append(res.output)
        if not res.ok and res.error:
            parts.append(f"[ERROR]\n{res.error}")
        if not parts:
            parts.append("(Executed successfully with no output.)")
        raw_out = "\n".join(parts)
        clipped = counter.truncate(raw_out, tool_output_token_limit)
        return (
            clipped,
            None,
            {
                "tool": "python",
                "ok": res.ok,
                "timed_out": res.timed_out,
                "code": code[:1200],
                "output_preview": clipped[:600],
                "error": res.error[:400] if res.error else "",
            },
        )

    if tc.name == "submit_answer":
        sub = kernel.submit_answer(
            answer_type=str(tc.arguments.get("type") or ""),
            answer=tc.arguments.get("answer"),
            reason=tc.arguments.get("reason"),
        )
        msg = json.dumps(sub, ensure_ascii=False)
        accepted_rec = sub["record"] if sub.get("accepted") else None
        return (
            msg,
            accepted_rec,
            {
                "tool": "submit_answer",
                "accepted": bool(sub.get("accepted")),
                "detail": msg[:400],
            },
        )

    msg = f"Tool không tồn tại: `{tc.name}`. Chỉ được dùng `python` hoặc `submit_answer`."
    return msg, None, {"tool": tc.name, "ok": False, "error": msg}


def run_attempt(
    client: ChatClient,
    kernel: PersistentKernel,
    rulebook_text: str,
    biz_readme: str,
    catalog_md: str,
    question_rec: Dict[str, Any],
    attempt_idx: int,
    engine: str = "pandas",
    max_turns: int = 16,
    max_output_tokens_per_turn: int = 6144,
    max_continues: int = 3,
    compact_trigger_tokens: int = 24000,
    tool_output_token_limit: int = 2500,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: Optional[int] = 20,
    enable_thinking: bool = True,
    tokenizer: Optional[TokenCounter] = None,
    biz_dir: Optional[Path] = None,
) -> AttemptResult:
    """Execute one full multi-turn solving attempt inside a persistent kernel."""
    t0 = time.perf_counter()
    qid = str(question_rec.get("id") or "")
    bid = str(question_rec.get("business_id") or "")
    counter = tokenizer or TokenCounter()

    messages: List[Dict[str, Any]] = build_initial_messages(
        rulebook_text=rulebook_text,
        biz_readme=biz_readme,
        catalog_md=catalog_md,
        question_rec=question_rec,
        engine=engine,
    )

    total_prompt = 0
    total_completion = 0
    total_cached = 0
    turns = 0
    continues_used = 0
    idle_text_turns = 0
    trace: List[Dict[str, Any]] = []
    final_record: Optional[Dict[str, Any]] = None
    last_error = ""

    for _ in range(max_turns):
        if len(messages) >= 7 and counter.count_messages(messages) >= compact_trigger_tokens:
            try:
                new_msgs, cp, cc, ccache = _cache_safe_compact(client, messages, biz_dir)
                if cp > 0 or len(new_msgs) < len(messages):
                    messages = new_msgs
                    total_prompt += cp
                    total_completion += cc
                    total_cached += ccache
                    trace.append({"event": "compact", "prompt_tokens": cp})
            except Exception as exc:
                last_error = f"compact_error: {exc}"

        turns += 1
        try:
            resp = client.chat(
                messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=attempt_idx,
                max_tokens=max_output_tokens_per_turn,
                enable_thinking=enable_thinking,
                biz_dir=biz_dir,
            )
        except Exception as exc:
            err_txt = str(exc).lower()
            is_ctx_400 = (
                len(messages) > 4
                and ("400" in err_txt or "context" in err_txt or "too long" in err_txt or "max_model_len" in err_txt)
            )
            if is_ctx_400:
                try:
                    new_msgs, cp, cc, ccache = _cache_safe_compact(client, messages, biz_dir)
                    messages = new_msgs
                    total_prompt += cp
                    total_completion += cc
                    total_cached += ccache
                except Exception:
                    # Hard fallback: preserve [system, initial_user] + short resume note (kernel state persists)
                    messages = [
                        messages[0],
                        messages[1],
                        {
                            "role": "user",
                            "content": (
                                "Ngữ cảnh trước vượt giới hạn token nên đã được rút gọn. "
                                "Mọi biến trong kernel Python/DuckDB vẫn còn nguyên; hãy kiểm tra nhanh và gọi `submit_answer`."
                            ),
                        },
                    ]
                trace.append({"event": "compact_on_400"})
                try:
                    resp = client.chat(
                        messages,
                        tools=TOOL_SCHEMAS,
                        tool_choice="auto",
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        seed=attempt_idx,
                        max_tokens=max_output_tokens_per_turn,
                        enable_thinking=enable_thinking,
                        biz_dir=biz_dir,
                    )
                except Exception as exc2:
                    last_error = f"llm_error: {exc2}"
                    break
            else:
                last_error = f"llm_error: {exc}"
                break

        total_prompt += resp.prompt_tokens
        total_completion += resp.completion_tokens
        total_cached += resp.cached_tokens

        messages.append(_assistant_msg_from_response(resp))

        if resp.tool_calls:
            idle_text_turns = 0
            for tc in resp.tool_calls:
                tool_out, accepted_rec, tc_trace = _handle_tool_call(
                    tc, kernel, counter, tool_output_token_limit
                )
                trace.append(tc_trace)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_out,
                    }
                )
                if accepted_rec is not None:
                    final_record = accepted_rec
                    break
            if final_record is not None:
                break
            if resp.finish_reason == "length" and continues_used < max_continues:
                continues_used += 1
                messages.append({"role": "user", "content": LENGTH_PROMPT})
            elif turns == max_turns - 2:
                messages.append(
                    {
                        "role": "user",
                        "content": "[NHẮC NHỞ]: Chỉ còn 2 lượt cuối, hãy tổng hợp kết quả đã kiểm chứng và gọi `submit_answer` ngay.",
                    }
                )
            elif turns == max_turns - 1:
                messages.append(
                    {
                        "role": "user",
                        "content": "[CẢNH BÁO LƯỢT CUỐI]: Đây là lượt cuối cùng! Hãy gọi `submit_answer` ngay lập tức với kết quả đã kiểm chứng chuẩn Rulebook §9 (hoặc `abstain` nếu chưa chắc chắn).",
                    }
                )
        else:
            if resp.finish_reason == "length" and continues_used < max_continues:
                continues_used += 1
                messages.append({"role": "user", "content": LENGTH_PROMPT})
                trace.append({"event": "length_resume"})
            elif idle_text_turns < 1 and continues_used < max_continues:
                idle_text_turns += 1
                continues_used += 1
                messages.append({"role": "user", "content": CONTINUE_PROMPT})
                trace.append({"event": "continue_nudge"})
            else:
                last_error = "no_submit_after_nudges"
                break

    if final_record is None and kernel.submitted_record is not None:
        final_record = kernel.submitted_record

    ok = final_record is not None
    if final_record is None:
        final_record = {"type": "abstain"}
        if not last_error:
            last_error = "max_turns_reached"

    return AttemptResult(
        question_id=qid,
        business_id=bid,
        attempt_idx=attempt_idx,
        engine=engine,
        ok=ok,
        record=final_record,
        turns=turns,
        prompt_tokens=total_prompt,
        completion_tokens=total_completion,
        cached_tokens=total_cached,
        elapsed_sec=time.perf_counter() - t0,
        error="" if ok else last_error,
        trace=trace,
    )
