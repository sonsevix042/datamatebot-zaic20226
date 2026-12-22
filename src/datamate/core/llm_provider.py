"""LLM provider abstractions: Mock, vLLM (LoRA hot-swap), Ollama (2-model GGUF), and OpenAI-compatible API."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Protocol

from .prompts import apply_chat_template_safe


class LLMBackend(Protocol):
    """Chat-completion interface implemented by vLLM, Ollama, API, or mock backends."""

    def generate(
        self,
        messages_batch: List[List[Dict[str, str]]],
        n: int = 1,
        temperature: float = 0.0,
        max_new_tokens: int = 768,
        use_lora: bool = True,
    ) -> List[List[str]]:
        ...


class MockLLMProvider:
    """Deterministic local backend for unit tests, Mock E2E, and 0-CU UI demos."""

    is_external_third_party: bool = False

    def __init__(
        self,
        scripted_responses: Optional[List[List[str]]] = None,
        handler: Optional[Callable[[List[Dict[str, str]], int, float, bool], List[str]]] = None,
        fail_first_code_attempts: int = 0,
    ) -> None:
        self._queue: List[List[str]] = list(scripted_responses or [])
        self._handler = handler
        self._remaining_failures = int(fail_first_code_attempts)
        self.call_history: List[Dict[str, Any]] = []

    def generate(
        self,
        messages_batch: List[List[Dict[str, str]]],
        n: int = 1,
        temperature: float = 0.0,
        max_new_tokens: int = 768,
        use_lora: bool = True,
    ) -> List[List[str]]:
        self.call_history.append(
            {
                "use_lora": use_lora,
                "n": n,
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
                "num_messages": len(messages_batch),
            }
        )
        outputs: List[List[str]] = []
        for msgs in messages_batch:
            if self._queue:
                item = self._queue.pop(0)
                if len(item) >= n:
                    outputs.append(item[:n])
                else:
                    outputs.append(item + [item[-1]] * (n - len(item)))
                continue

            if self._handler is not None:
                res = self._handler(msgs, n, temperature, use_lora)
                if len(res) >= n:
                    outputs.append(res[:n])
                else:
                    outputs.append(res + [res[-1]] * (n - len(res)))
                continue

            if not use_lora:
                outputs.append([self._default_synthesizer_reply(msgs)] * n)
            else:
                outputs.append([self._default_code_reply(msgs) for _ in range(n)])
        return outputs

    def _default_code_reply(self, msgs: List[Dict[str, str]]) -> str:
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            return "```python\nraise ValueError('Simulated transient syntax/value error for repair test')\n```"

        user_txt = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user").lower()
        q_line = user_txt
        for line in user_txt.splitlines():
            if line.strip().startswith("- câu hỏi:"):
                q_line = line.split(":", 1)[1].strip()
                break

        if "câu hỏi mơ hồ" in q_line or "trước hay sau" in q_line:
            return (
                "```python\n"
                "CLARIFICATION_QUESTION = 'Bạn muốn tính doanh thu trước hay sau giảm giá trên đơn?'\n"
                "ANSWER_TYPE = 'abstain'\n"
                "ANSWER = None\n"
                "```"
            )

        if "store_pos.sqlite" in user_txt or ".sqlite" in user_txt:
            return """```python
from datamate.core.vn_utils import round_half_up_int, open_sqlite_ro
con = open_sqlite_ro(next(p for p in CLEAN_FILES if p.suffix == '.sqlite'))
if "biểu đồ" in {q_repr} or "tháng" in {q_repr}:
    rows = con.execute("SELECT substr(ngay_dat, 1, 7) AS thang, SUM(tong_thanh_toan) AS doanh_thu FROM don_hang WHERE lower(trang_thai) = 'hoàn thành' GROUP BY 1 ORDER BY 1").fetchall()
    assert len(rows) > 0
    ANSWER_TYPE = "table"
    ANSWER = {{"columns": ["Tháng", "Doanh thu"], "rows": [[r[0], round_half_up_int(r[1])] for r in rows]}}
else:
    val = con.execute("SELECT COALESCE(SUM(tong_thanh_toan), 0) FROM don_hang WHERE lower(trang_thai) = 'hoàn thành'").fetchone()[0]
    ANSWER_TYPE = "number"
    ANSWER = round_half_up_int(val)
con.close()
```""".format(q_repr=repr(q_line))

        return """```python
import csv
from collections import defaultdict

csv_files = [p for p in CLEAN_FILES if p.suffix.lower() == '.csv' and 'chi_phi' not in p.name.lower()]
target = csv_files[0] if csv_files else CLEAN_FILES[0]
with target.open('r', encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
assert len(rows) > 0

rev_by_month = defaultdict(int)
total_rev = 0
for r in rows:
    status = normalize_vi_text(r.get('Trạng thái') or r.get('trang_thai') or r.get('status') or 'Hoàn thành').lower()
    if any(bad in status for bad in ('hủy', 'huỷ', 'trả')):
        continue
    amt = parse_vn_number(r.get('Thành tiền') or r.get('thanh_tien') or r.get('Thanh tien') or 0)
    if amt is None:
        qty = parse_vn_number(r.get('Số lượng') or r.get('sl') or 1) or 1
        price = parse_vn_number(r.get('Đơn giá') or r.get('don_gia') or 0) or 0
        amt = qty * price
    val = round_half_up_int(amt)
    total_rev += val
    d_iso = parse_vn_date(r.get('Ngày') or r.get('ngay') or r.get('date') or '')
    if d_iso:
        rev_by_month[d_iso[:7]] += val

q_text = {q_repr}
if 'biểu đồ' in q_text or 'theo tháng' in q_text or 'xu hướng' in q_text or 'so sánh' in q_text:
    ANSWER_TYPE = 'table'
    ANSWER = {{
        'columns': ['Tháng', 'Doanh thu'],
        'rows': [[m, rev_by_month[m]] for m in sorted(rev_by_month)],
    }}
else:
    ANSWER_TYPE = 'number'
    ANSWER = total_rev
```""".format(q_repr=repr(q_line))

    @staticmethod
    def _default_synthesizer_reply(msgs: List[Dict[str, str]]) -> str:
        user_txt = "\n".join(m.get("content", "") for m in msgs if m.get("role") == "user")
        rec: Optional[Dict[str, Any]] = None
        marker = "```json\n"
        idx = user_txt.rfind(marker)
        if idx != -1:
            end = user_txt.find("\n```", idx + len(marker))
            if end != -1:
                try:
                    rec = json.loads(user_txt[idx + len(marker) : end])
                except json.JSONDecodeError:
                    rec = None
        if not rec:
            return "Mình đã chạy phân tích dữ liệu xong. Bạn có thể xem chi tiết kết quả và mã Python ở bên dưới."
        rtype = rec.get("type")
        ans = rec.get("answer")
        if rtype == "number" and isinstance(ans, (int, float)):
            formatted = f"{int(ans):,}".replace(",", ".") if float(ans).is_integer() else f"{ans:,.2f}"
            return (
                f"Tổng giá trị tính được từ dữ liệu là **{formatted}**.\n\n"
                "- **Cách tính:** Hệ thống đã đọc dữ liệu sạch, chuẩn hóa định dạng số/ngày Việt Nam và loại trừ các đơn hủy/trả.\n"
                "- **Gợi ý tiếp theo:** Bạn có muốn xem phân bổ theo từng tháng hoặc vẽ biểu đồ so sánh không?"
            )
        if rtype == "percent" and isinstance(ans, (int, float)):
            return f"Tỉ lệ tính được là **{ans}%** (làm tròn 2 chữ số thập phân theo dữ liệu sạch)."
        if rtype == "table" and isinstance(ans, dict):
            nrows = len(ans.get("rows", []))
            return (
                f"Mình đã tổng hợp bảng kết quả gồm **{nrows} dòng** theo dữ liệu bạn tải lên "
                "(đã hiển thị bảng và biểu đồ tương tác ở bên dưới)."
            )
        if rtype == "unanswerable":
            return f"Dữ liệu hiện tại chưa đủ để trả lời chính xác câu hỏi này ({rec.get('reason', 'thiếu dữ liệu')})."
        if rtype == "abstain":
            return "Mình chưa đủ chắc chắn để đưa ra con số cuối cùng cho câu hỏi này."
        return f"Kết quả tính toán từ dữ liệu: **{ans}**."


class VLLMLoRAProvider:
    """Colab/GPU vLLM backend with Prefix Caching and 0-MB-VRAM LoRA Hot-Swapping."""

    is_external_third_party: bool = False

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-8B",
        lora_path: Optional[str] = None,
        lora_name: str = "analyst_lora",
        max_model_len: int = 12288,
        gpu_memory_utilization: float = 0.90,
        max_num_seqs: int = 16,
        quantization: Optional[str] = "fp8",
        dtype: str = "bfloat16",
        enable_thinking: bool = False,
    ) -> None:
        from vllm import LLM  # type: ignore

        llm_kwargs: Dict[str, Any] = {
            "model": model_name,
            "max_model_len": max_model_len,
            "enable_prefix_caching": True,
            "enable_lora": bool(lora_path),
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_num_seqs": max_num_seqs,
            "dtype": dtype,
        }
        if quantization:
            llm_kwargs["quantization"] = quantization

        self.llm = LLM(**llm_kwargs)
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = int(max_model_len)
        self.enable_thinking = enable_thinking
        self.lora_req = None
        if lora_path:
            from vllm.lora.request import LoRARequest  # type: ignore

            self.lora_req = LoRARequest(lora_name, 1, str(lora_path))

    def _fit_prompt_to_budget(self, prompt: str, max_new_tokens: int) -> str:
        """Trim middle of an oversized prompt so vLLM never raises VLLMValidationError."""
        budget = max(256, self.max_model_len - int(max_new_tokens) - 32)
        try:
            ids = self.tok.encode(prompt, add_special_tokens=False)
        except Exception:
            return prompt
        if len(ids) <= budget:
            return prompt
        head_n = int(budget * 0.55)
        tail_n = max(64, budget - head_n - 8)
        kept = ids[:head_n] + ids[-tail_n:]
        return self.tok.decode(kept, skip_special_tokens=False)

    def generate(
        self,
        messages_batch: List[List[Dict[str, str]]],
        n: int = 1,
        temperature: float = 0.0,
        max_new_tokens: int = 768,
        use_lora: bool = True,
    ) -> List[List[str]]:
        from vllm import SamplingParams  # type: ignore

        prompts = [
            self._fit_prompt_to_budget(
                apply_chat_template_safe(
                    self.tok, m, add_generation_prompt=True, enable_thinking=self.enable_thinking
                ),
                max_new_tokens=max_new_tokens,
            )
            for m in messages_batch
        ]
        use_sample = n > 1 or temperature > 0.0
        params = SamplingParams(
            n=n,
            temperature=temperature if use_sample else 0.0,
            top_p=0.95 if use_sample else 1.0,
            max_tokens=max_new_tokens,
        )
        req = self.lora_req if (use_lora and self.lora_req is not None) else None
        outputs = self.llm.generate(prompts, params, lora_request=req)
        return [[cand.text for cand in out.outputs] for out in outputs]


class OllamaProvider:
    """Local Ollama provider using 2 separate models to prevent Catastrophic Forgetting:
    - `coder_model` (GGUF Q4_K_M/Q5_K_M merged from Analyst LoRA) when `use_lora=True`
    - `chat_model` (base instruct GGUF) when `use_lora=False`
    """

    is_external_third_party: bool = False

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        coder_model: str = "datamate-analyst-q4",
        chat_model: str = "qwen3:8b",
        timeout_sec: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.coder_model = coder_model
        self.chat_model = chat_model or coder_model
        self.timeout_sec = timeout_sec

    def _chat_once(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_new_tokens: int,
    ) -> str:
        url = f"{self.base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": max_new_tokens},
        }
        for attempt in range(2):
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return str(data.get("message", {}).get("content", ""))
            except urllib.error.HTTPError as exc:
                if attempt == 0 and "think" in payload and exc.code in (400, 422):
                    payload.pop("think", None)
                    continue
                raise
        return ""

    def generate(
        self,
        messages_batch: List[List[Dict[str, str]]],
        n: int = 1,
        temperature: float = 0.0,
        max_new_tokens: int = 768,
        use_lora: bool = True,
    ) -> List[List[str]]:
        model = self.coder_model if use_lora else self.chat_model
        results: List[List[str]] = []
        for msgs in messages_batch:
            cands = [self._chat_once(model, msgs, temperature, max_new_tokens) for _ in range(n)]
            results.append(cands)
        return results


class OpenAICompatibleAPIProvider:
    """OpenAI-compatible `/chat/completions` client (Colab vLLM server, OpenAI, Gemini OpenAI endpoint, Groq...).

    By default `is_external_third_party=True`, so `DataMateAgent` blocks sending Competition Data (`data/`).
    Only self-hosted Colab/local vLLM endpoints may explicitly set `is_external_third_party=False`.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        lora_model_name: str = "analyst_lora",
        base_model_name: Optional[str] = None,
        is_external_third_party: bool = True,
        timeout_sec: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.lora_model_name = lora_model_name
        self.base_model_name = base_model_name or lora_model_name
        self.is_external_third_party = is_external_third_party
        self.timeout_sec = timeout_sec

    def _complete_once(
        self,
        model: str,
        messages: List[Dict[str, str]],
        n: int,
        temperature: float,
        max_new_tokens: int,
    ) -> List[str]:
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "n": n,
            "temperature": temperature if (n > 1 or temperature > 0.0) else 0.0,
            "max_tokens": max_new_tokens,
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices", [])
        return [str(c.get("message", {}).get("content", "")) for c in choices] or [""]

    def generate(
        self,
        messages_batch: List[List[Dict[str, str]]],
        n: int = 1,
        temperature: float = 0.0,
        max_new_tokens: int = 768,
        use_lora: bool = True,
    ) -> List[List[str]]:
        model = self.lora_model_name if use_lora else self.base_model_name
        out: List[List[str]] = []
        for msgs in messages_batch:
            cands = self._complete_once(model, msgs, n, temperature, max_new_tokens)
            if len(cands) < n:
                # Some providers ignore `n > 1`; top up sequentially.
                for _ in range(n - len(cands)):
                    cands.extend(self._complete_once(model, msgs, 1, max(0.3, temperature), max_new_tokens))
            out.append(cands[:n])
        return out
