"""Backward-compatible shim: use `datamate.core.prompts`."""

from .core.prompts import (  # noqa: F401
    CHATBOT_SYSTEM_PROMPT,
    GENERAL_RULES_HEADER,
    SYNTHESIZER_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    apply_chat_template_safe,
    build_chatbot_code_messages,
    build_messages,
    build_repair_message,
    build_synthesizer_messages,
    extract_python_code,
    strip_thinking_tags,
)
