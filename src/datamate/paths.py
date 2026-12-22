"""Backward-compatible shim: use `datamate.core.hygiene`."""

from .core.hygiene import (  # noqa: F401
    MOJIBAKE_MARKERS,
    assert_safe_for_external_api,
    file_md5,
    find_mojibake_duplicates,
    get_split_paths,
    is_competition_data_path,
    is_mojibake_name,
    is_pii_column_name,
    list_business_files,
)
