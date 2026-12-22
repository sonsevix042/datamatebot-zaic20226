"""Backward-compatible shim: use `datamate.core.agent`."""

from .core.agent import DataMateAgent  # noqa: F401
from .core.llm_provider import LLMBackend  # noqa: F401
