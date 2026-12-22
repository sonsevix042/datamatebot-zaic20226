"""OpenAI-compatible chat client for vLLM/SGLang tool calling + Mock client for 0-CU tests."""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol

from ..core.hygiene import assert_safe_for_external_api


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]
    raw_arguments: str = ""
    parse_error: Optional[str] = None


@dataclass
class ChatResponse:
    content: str = ""
    reasoning_content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    raw: Dict[str, Any] = field(default_factory=dict)


class ChatClient(Protocol):
    """Protocol implemented by OpenAIChatClient and MockToolLLMClient."""

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: Optional[int] = 20,
        seed: Optional[int] = None,
        max_tokens: int = 6144,
        enable_thinking: bool = True,
        biz_dir: Optional[Path] = None,
    ) -> ChatResponse:
        ...


def _is_local_base_url(base_url: str) -> bool:
    parsed = urllib.parse.urlparse(base_url)
    host = (parsed.hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def _parse_tool_calls(raw_calls: Any) -> List[ToolCall]:
    if not isinstance(raw_calls, list):
        return []
    out: List[ToolCall] = []
    for idx, tc in enumerate(raw_calls):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or tc.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        tc_id = str(tc.get("id") or f"call_{idx}")
        if isinstance(raw_args, dict):
            out.append(ToolCall(id=tc_id, name=name, arguments=raw_args, raw_arguments=json.dumps(raw_args)))
            continue
        raw_str = str(raw_args or "{}")
        try:
            parsed = json.loads(raw_str)
            if not isinstance(parsed, dict):
                parsed = {"value": parsed}
            out.append(ToolCall(id=tc_id, name=name, arguments=parsed, raw_arguments=raw_str))
        except json.JSONDecodeError as exc:
            out.append(
                ToolCall(
                    id=tc_id,
                    name=name,
                    arguments={},
                    raw_arguments=raw_str,
                    parse_error=f"JSONDecodeError: {exc}",
                )
            )
    return out


class OpenAIChatClient:
    """HTTP client targeting vLLM or SGLang `/v1/chat/completions`."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen/Qwen3.5-9B",
        api_key: str = "EMPTY",
        timeout: float = 300.0,
        backend_type: str = "vllm",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = f"{self.base_url}/v1"
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.backend_type = backend_type

        import httpx  # type: ignore

        self._http = httpx.Client(timeout=self.timeout)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: Optional[int] = 20,
        seed: Optional[int] = None,
        max_tokens: int = 6144,
        enable_thinking: bool = True,
        biz_dir: Optional[Path] = None,
    ) -> ChatResponse:
        if biz_dir is not None and not _is_local_base_url(self.base_url):
            assert_safe_for_external_api(biz_dir)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if float(temperature) > 0:
            payload["top_p"] = float(top_p)
            if top_k is not None:
                payload["top_k"] = int(top_k)
        if seed is not None:
            payload["seed"] = int(seed)
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        resp = self._http.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tok = int(prompt_details.get("cached_tokens") or usage.get("cached_tokens") or 0)

        return ChatResponse(
            content=str(msg.get("content") or ""),
            reasoning_content=str(msg.get("reasoning_content") or msg.get("reasoning") or ""),
            tool_calls=_parse_tool_calls(msg.get("tool_calls")),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=cached_tok,
            raw=data,
        )

    def probe(self) -> Dict[str, Any]:
        """Verify `/models` endpoint is alive."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = self._http.get(f"{self.base_url}/models", headers=headers)
        r.raise_for_status()
        return r.json()

    def close(self) -> None:
        self._http.close()


class MockToolLLMClient:
    """Deterministic tool-calling mock backend for 0-CU unit & E2E tests."""

    def __init__(
        self,
        scripted: Optional[List[ChatResponse]] = None,
        handler: Optional[Callable[[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], Optional[Any], Optional[int], bool], ChatResponse]] = None,
    ) -> None:
        self._queue = list(scripted or [])
        self._handler = handler
        self.calls: List[Dict[str, Any]] = []

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: Optional[int] = 20,
        seed: Optional[int] = None,
        max_tokens: int = 6144,
        enable_thinking: bool = True,
        biz_dir: Optional[Path] = None,
    ) -> ChatResponse:
        self.calls.append(
            {
                "num_messages": len(messages),
                "tool_choice": tool_choice,
                "temperature": temperature,
                "seed": seed,
                "enable_thinking": enable_thinking,
            }
        )
        if self._queue:
            return self._queue.pop(0)
        if self._handler is not None:
            return self._handler(messages, tools, tool_choice, seed, enable_thinking)
        return ChatResponse(
            content="Không có handler cho mock.",
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=20,
        )
