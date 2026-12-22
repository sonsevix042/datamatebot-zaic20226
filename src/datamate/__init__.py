"""Core package for DataMate Analyst Chatbot & Benchmark Engine (Code-as-Action)."""

__version__ = "0.2.0"

from .config import ProjectConfig, is_colab, load_config, resolve_data_root
from .core.hygiene import (
    assert_safe_for_external_api,
    find_mojibake_duplicates,
    get_split_paths,
    is_competition_data_path,
    is_mojibake_name,
    list_business_files,
)

__all__ = [
    "__version__",
    "ProjectConfig",
    "load_config",
    "is_colab",
    "resolve_data_root",
    "is_mojibake_name",
    "list_business_files",
    "find_mojibake_duplicates",
    "get_split_paths",
    "is_competition_data_path",
    "assert_safe_for_external_api",
]
