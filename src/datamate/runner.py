"""Backward-compatible shim: use `datamate.core.runner`."""

from .core.runner import (  # noqa: F401
    ExecutionResult,
    _build_sandbox_env,
    run_python_code,
)
