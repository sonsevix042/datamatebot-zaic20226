"""DataMate Analyst Chatbot — Streamlit Web UI (Plan v2).

Run locally:
    PYTHONPATH=src streamlit run app/main.py
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import streamlit as st

from datamate.chatbot.conversation import ConversationManager
from datamate.config import load_config
from datamate.core.agent import DataMateAgent
from datamate.core.hygiene import is_competition_data_path
from datamate.core.llm_provider import (
    MockLLMProvider,
    OllamaProvider,
    OpenAICompatibleAPIProvider,
)
from datamate.core.schema_profiler import format_schema_card_md, profile_business
from datamate.core.voting import AdaptiveVotingConfig


def _list_demo_shops(demo_root: Path) -> List[Path]:
    if not demo_root.is_dir():
        return []
    return sorted([p for p in demo_root.iterdir() if p.is_dir()], key=lambda p: p.name)


def _save_uploaded_files(uploaded_files: List[Any], session_dir: Path) -> Path:
    upload_biz = session_dir / "uploaded_shop"
    if upload_biz.exists():
        shutil.rmtree(upload_biz, ignore_errors=True)
    upload_biz.mkdir(parents=True, exist_ok=True)
    for uf in uploaded_files:
        safe_name = Path(uf.name).name
        (upload_biz / safe_name).write_bytes(uf.getvalue())
    return upload_biz


def _build_backend(
    provider_key: str,
    ollama_url: str,
    ollama_coder: str,
    ollama_chat: str,
    vllm_base: str,
    vllm_model: str,
    api_base: str,
    api_model: str,
    api_key: str,
) -> Any:
    if provider_key == "ollama":
        return OllamaProvider(base_url=ollama_url, coder_model=ollama_coder, chat_model=ollama_chat)
    if provider_key == "vllm_endpoint":
        return OpenAICompatibleAPIProvider(
            base_url=vllm_base,
            api_key=api_key,
            lora_model_name=vllm_model,
            base_model_name=vllm_model,
            is_external_third_party=False,
        )
    if provider_key == "external_api":
        return OpenAICompatibleAPIProvider(
            base_url=api_base,
            api_key=api_key,
            lora_model_name=api_model,
            base_model_name=api_model,
            is_external_third_party=True,
        )
    return MockLLMProvider()


def _render_result_visuals(msg: Dict[str, Any]) -> None:
    rec = msg.get("record")
    if isinstance(rec, dict) and rec.get("type") == "table":
        ans = rec.get("answer") or {}
        cols = ans.get("columns") or []
        rows = ans.get("rows") or []
        if cols and rows:
            try:
                import pandas as pd  # type: ignore

                st.dataframe(pd.DataFrame(rows, columns=cols), use_container_width=True)
            except ImportError:
                st.table([dict(zip(cols, r)) for r in rows])

    chart_spec = msg.get("chart_spec")
    if isinstance(chart_spec, dict) and chart_spec.get("data"):
        try:
            st.plotly_chart(chart_spec, use_container_width=True)
        except Exception:
            st.json(chart_spec)
    elif msg.get("chart_png_bytes"):
        st.image(msg["chart_png_bytes"])

    code = msg.get("code")
    if code:
        meta = msg.get("voting_meta") or {}
        badge = (
            f"turns={msg.get('turns', 1)} | "
            f"votes={meta.get('votes', 1)}/{meta.get('valid_total', 1)} | "
            f"{msg.get('elapsed_sec', 0)}s"
        )
        if msg.get("used_adaptive_escalation"):
            badge += " | Adaptive Voting n=3"
        with st.expander(f"Xem code Python & kết quả thực thi ({badge})"):
            st.code(code, language="python")
            if rec is not None:
                st.caption("Kết quả chuẩn hóa từ sandbox:")
                st.json(rec)
            if msg.get("stdout"):
                st.caption("Stdout:")
                st.text(msg["stdout"])
            if msg.get("stderr"):
                st.caption("Stderr:")
                st.text(msg["stderr"])


def main() -> None:
    st.set_page_config(page_title="DataMate Analyst Chatbot", page_icon="📊", layout="wide")
    cfg = load_config(REPO_ROOT / "configs/default.yaml")

    if "session_tmp_dir" not in st.session_state:
        st.session_state.session_tmp_dir = tempfile.mkdtemp(prefix="datamate_ui_")
    if "conversation" not in st.session_state:
        st.session_state.conversation = ConversationManager(
            max_history_turns=int(cfg.chatbot.get("max_history_turns", 6))
        )
    if "ui_messages" not in st.session_state:
        st.session_state.ui_messages = []
    if "active_biz_signature" not in st.session_state:
        st.session_state.active_biz_signature = None

    with st.sidebar:
        st.title("DataMate Analyst")
        st.caption("Code-as-Action • Tiếng Việt • LoRA Hot-Swap & Adaptive Voting")

        source_mode = st.radio(
            "Nguồn dữ liệu",
            ["Dữ liệu mẫu sạch (demo_data)", "Tải file tự do (CSV / XLSX / SQLite)"],
        )

        active_biz_dir: Optional[Path] = None
        if source_mode.startswith("Dữ liệu mẫu"):
            demos = _list_demo_shops(REPO_ROOT / "demo_data")
            if not demos:
                st.warning("Chưa có `demo_data/`. Hãy chạy `python scripts/generate_demo_data.py`.")
            else:
                shop_names = [d.name for d in demos]
                chosen_name = st.selectbox("Chọn cửa hàng demo", shop_names)
                active_biz_dir = REPO_ROOT / "demo_data" / chosen_name
                sig = f"demo:{chosen_name}"
        else:
            uploads = st.file_uploader(
                "Kéo thả file dữ liệu (không cần README/rulebook)",
                type=["csv", "xlsx", "xlsm", "sqlite", "sqlite3", "db"],
                accept_multiple_files=True,
            )
            if uploads:
                sig = "upload:" + ",".join(f"{u.name}:{u.size}" for u in uploads)
                if st.session_state.active_biz_signature != sig:
                    active_biz_dir = _save_uploaded_files(uploads, Path(st.session_state.session_tmp_dir))
                else:
                    active_biz_dir = Path(st.session_state.session_tmp_dir) / "uploaded_shop"
            else:
                sig = "upload:empty"
                st.info("Hãy tải lên ít nhất 1 file `.csv`, `.xlsx` hoặc `.sqlite`.")

        if active_biz_dir is not None and st.session_state.active_biz_signature != sig:
            st.session_state.active_biz_signature = sig
            st.session_state.conversation.clear()
            st.session_state.ui_messages = []
            st.session_state.schema_card = format_schema_card_md(
                profile_business(active_biz_dir),
                max_chars=int(cfg.agent.get("max_schema_chars", 7000)),
            )

        st.divider()
        voting_mode = st.radio(
            "Chế độ trả lời",
            ["Nhanh (n=1, tự nâng n=3 khi sửa lỗi)", "Kiểm chứng kỹ (n=3)"],
        )
        thorough = voting_mode.startswith("Kiểm chứng")

        as_of_date = st.date_input("Ngày hôm nay (as_of_date)", value=dt.date(2026, 8, 31)).isoformat()

        st.divider()
        provider_label = st.selectbox(
            "Backend LLM",
            [
                "Mock Demo (0 CU, chạy ngay offline)",
                "Local Ollama GGUF (2 model Coder + Chat)",
                "Colab vLLM Endpoint (LoRA Hot-Swap)",
                "API Fallback (OpenAI / Gemini / Groq)",
            ],
        )
        provider_map = {
            "Mock Demo (0 CU, chạy ngay offline)": "mock",
            "Local Ollama GGUF (2 model Coder + Chat)": "ollama",
            "Colab vLLM Endpoint (LoRA Hot-Swap)": "vllm_endpoint",
            "API Fallback (OpenAI / Gemini / Groq)": "external_api",
        }
        provider_key = provider_map[provider_label]

        ollama_url = cfg.chatbot.get("ollama_base_url", "http://localhost:11434")
        ollama_coder = cfg.chatbot.get("ollama_coder_model", "datamate-analyst-q4")
        ollama_chat = cfg.chatbot.get("ollama_chat_model", "qwen3:8b")
        vllm_base = cfg.chatbot.get("vllm_api_base", "")
        vllm_model = cfg.model.get("name", "Qwen/Qwen3-8B")
        api_base = cfg.chatbot.get("api_base_url", "")
        api_model = cfg.chatbot.get("api_model", "")
        api_key = ""

        if provider_key == "ollama":
            ollama_url = st.text_input("Ollama URL", value=ollama_url)
            ollama_coder = st.text_input("Coder GGUF model (Tầng 1)", value=ollama_coder)
            ollama_chat = st.text_input("Chat GGUF model (Tầng 2)", value=ollama_chat)
        elif provider_key == "vllm_endpoint":
            vllm_base = st.text_input("Colab vLLM Base URL", value=vllm_base, placeholder="https://.../v1")
            vllm_model = st.text_input("Served model / LoRA name", value=vllm_model)
            api_key = st.text_input("Bearer token (nếu có)", type="password")
        elif provider_key == "external_api":
            api_base = st.text_input("OpenAI-compatible Base URL", value=api_base, placeholder="https://api.openai.com/v1")
            api_model = st.text_input("Model name", value=api_model, placeholder="gpt-4o-mini")
            api_key = st.text_input("API Key", value=os.environ.get("OPENAI_API_KEY", ""), type="password")
            if active_biz_dir and is_competition_data_path(active_biz_dir):
                st.error("Cảnh báo thể lệ: Dữ liệu thi trong `data/` bị chặn gửi ra API bên thứ ba.")

        if st.button("Xóa lịch sử hội thoại", use_container_width=True):
            st.session_state.conversation.clear()
            st.session_state.ui_messages = []
            st.rerun()

    st.header("Trợ lý Phân tích Dữ liệu Doanh nghiệp")
    if active_biz_dir is None:
        st.info("Chọn một cửa hàng mẫu hoặc tải file dữ liệu ở thanh bên để bắt đầu.")
        return

    with st.expander("Schema Card tự động (cột, mẫu dòng & giá trị phân loại)", expanded=False):
        st.markdown(st.session_state.get("schema_card", ""))

    for msg in st.session_state.ui_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_result_visuals(msg)

    prompt = st.chat_input("Hỏi về doanh thu, top sản phẩm, chi phí hoặc yêu cầu vẽ biểu đồ...")
    if not prompt:
        return

    st.session_state.ui_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    backend = _build_backend(
        provider_key, ollama_url, ollama_coder, ollama_chat, vllm_base, vllm_model, api_base, api_model, api_key
    )
    voting_cfg = AdaptiveVotingConfig(
        default_n=int(cfg.voting.get("chatbot_default_n", 1)),
        escalated_n=int(cfg.voting.get("chatbot_thorough_n", 3)),
        escalate_on_repair=bool(cfg.voting.get("adaptive_escalate_on_repair", True)),
    )
    agent = DataMateAgent(
        backend=backend,
        exec_timeout_sec=int(cfg.agent.get("exec_timeout_sec", 15)),
        max_memory_mb=int(cfg.agent.get("max_memory_mb", 2048)),
        max_new_tokens=int(cfg.agent.get("max_new_tokens", 768)),
        max_schema_chars=int(cfg.agent.get("max_schema_chars", 7000)),
        voting_config=voting_cfg,
    )

    with st.chat_message("assistant"):
        with st.spinner("Đang viết code phân tích và thực thi trong sandbox..."):
            try:
                res = agent.answer_turn(
                    question=prompt,
                    biz_dir=active_biz_dir,
                    as_of_date=as_of_date,
                    conversation=st.session_state.conversation,
                    thorough=thorough,
                    max_repair=int(cfg.agent.get("max_repair", 2)),
                    schema_card=st.session_state.get("schema_card"),
                )
            except PermissionError as exc:
                st.error(str(exc))
                return
            except Exception as exc:
                st.error(f"Lỗi khi gọi LLM backend: {exc}")
                return

        st.markdown(res["answer_text"])
        _render_result_visuals(res)
        st.session_state.ui_messages.append(
            {
                "role": "assistant",
                "content": res["answer_text"],
                "record": res.get("record"),
                "code": res.get("code"),
                "stdout": res.get("stdout"),
                "stderr": res.get("stderr"),
                "turns": res.get("turns"),
                "voting_meta": res.get("voting_meta"),
                "chart_spec": res.get("chart_spec"),
                "chart_png_bytes": res.get("chart_png_bytes"),
                "used_adaptive_escalation": res.get("used_adaptive_escalation"),
                "elapsed_sec": res.get("elapsed_sec"),
            }
        )


if __name__ == "__main__":
    main()
