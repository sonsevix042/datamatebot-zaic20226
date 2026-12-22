"""Backward-compatible shim: use `datamate.core.schema_profiler`."""

from .core.schema_profiler import (  # noqa: F401
    _group_split_files,
    _is_safe_categorical_column,
    format_schema_card_md,
    profile_business,
    save_profile,
)
