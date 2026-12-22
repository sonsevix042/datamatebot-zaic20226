"""Configuration loader with stdlib-safe YAML fallback for local and Colab environments."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def default_config_dict() -> dict[str, Any]:
    """Return built-in default configuration matching configs/default.yaml."""
    return {
        "paths": {
            "local_data_root": "data",
            "colab_drive_root": "/content/drive/MyDrive/datamate-bot",
            "colab_work_root": "/content/work",
            "artifacts_dir": "artifacts",
        },
        "model": {
            "name": "Qwen/Qwen3.5-9B",
            "candidates": ["Qwen/Qwen3.5-9B", "Qwen/Qwen3-8B", "Qwen/Qwen2.5-Coder-7B-Instruct"],
            "quantization": "fp8",
            "load_in_4bit": True,
            "enable_thinking": True,
            "max_seq_length_infer": 32768,
            "max_seq_length_train": 8192,
            "max_seq_length_train_fallback": 6144,
        },
        "serving": {
            "default_backend": "vllm",
            "host": "127.0.0.1",
            "port": 8000,
            "profiles": {
                "l4_fp8": {
                    "quantization": "fp8",
                    "kv_cache_dtype": "fp8",
                    "max_model_len": 32768,
                    "gpu_memory_utilization": 0.90,
                    "max_num_seqs": 8,
                    "workers": 4,
                    "kernel_mem_mb": 6144,
                    "duckdb_mem_gb": 4,
                    "compact_trigger_tokens": 24000,
                },
                "a100_bf16": {
                    "quantization": None,
                    "kv_cache_dtype": "auto",
                    "max_model_len": 65536,
                    "gpu_memory_utilization": 0.90,
                    "max_num_seqs": 16,
                    "workers": 8,
                    "kernel_mem_mb": 10240,
                    "duckdb_mem_gb": 6,
                    "compact_trigger_tokens": 48000,
                },
            },
        },
        "harness": {
            "max_turns": 12,
            "max_output_tokens_per_turn": 6144,
            "max_continues": 3,
            "kernel_timeout_sec": 90,
            "hard_stop_sec": 240,
            "max_output_chars": 20000,
            "tool_output_token_limit": 2500,
            "align_readings": 5,
            "align_early_stop": 3,
            "smoke_max_votes": 4,
            "val_max_votes": 6,
            "public_max_votes": 6,
            "vote_lead_margin": 2,
            "vote_min_count": 2,
            "lone_max_attempts": 2,
            "sampling": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
            },
        },
        "vllm": {
            "enable_prefix_caching": True,
            "gpu_memory_utilization": 0.90,
            "max_model_len": 12288,
            "max_num_seqs": 16,
            "group_by_business": True,
            "quantization": "fp8",
            "enable_lora": True,
        },
        "agent": {
            "max_repair": 2,
            "exec_timeout_sec": 15,
            "max_memory_mb": 2048,
            "max_new_tokens": 768,
            "max_schema_chars": 7000,
        },
        "sft": {
            "lora_r": 16,
            "lora_alpha": 16,
            "learning_rate": 1.5e-4,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "num_train_epochs": 2,
            "save_steps": 50,
            "save_total_limit": 3,
            "train_on_responses_only": True,
            "use_gradient_checkpointing": "unsloth",
            "bf16": True,
            "smoke_samples": 200,
            "rft_k": 4,
            "rft_temperature": 0.6,
            "rft_max_per_question": 2,
        },
        "voting": {
            "benchmark_n_samples": 5,
            "n_samples": 5,  # backward-compatible alias of benchmark_n_samples
            "chatbot_default_n": 1,
            "chatbot_thorough_n": 3,
            "temperature": 0.6,
            "min_agreement": 3,
            "adaptive_escalate_on_repair": True,
        },
        "chatbot": {
            "default_provider": "mock",
            "ollama_base_url": "http://localhost:11434",
            "ollama_coder_model": "datamate-analyst-q4",
            "ollama_chat_model": "qwen3:8b",
            "vllm_api_base": "",
            "vllm_lora_name": "analyst_lora",
            "api_base_url": "",
            "api_model": "",
            "max_history_turns": 6,
        },
        "budget_colab_pro": {
            "total_units": 450,
            "l4_cu_per_hour": 5.0,
            "week1_local": 0,
            "week2_baseline_l4": 45,
            "week3_rft_and_sft": 180,
            "week4_chatbot_and_demo": 75,
            "reserve": 150,
        },
    }


def _split_inline_list(inner: str) -> list[str]:
    """Split the inside of an inline YAML list on commas that are not inside quotes."""
    items: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    for ch in inner:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch == ",":
            items.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if "".join(buf).strip():
        items.append("".join(buf))
    return items


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val.startswith("[") and val.endswith("]"):
        return [_parse_scalar(x) for x in _split_inline_list(val[1:-1]) if x.strip()]
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in {"null", "none", "~"}:
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _strip_comment(line: str) -> str:
    quote: str | None = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i]
    return line


def _simple_yaml_parse(text: str) -> dict[str, Any]:
    """Indentation-aware minimal YAML parser for environments without PyYAML."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = _strip_comment(raw_line).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest == "":
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(rest)
    return root


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


@dataclass
class ProjectConfig:
    """Resolved configuration container for local CPU and Google Colab Pro."""

    raw: dict[str, Any] = field(default_factory=default_config_dict)

    @property
    def paths(self) -> dict[str, Any]:
        return self.raw["paths"]

    @property
    def model(self) -> dict[str, Any]:
        return self.raw["model"]

    @property
    def serving(self) -> dict[str, Any]:
        return self.raw["serving"]

    @property
    def harness(self) -> dict[str, Any]:
        return self.raw["harness"]

    @property
    def vllm(self) -> dict[str, Any]:
        return self.raw["vllm"]

    @property
    def agent(self) -> dict[str, Any]:
        return self.raw["agent"]

    @property
    def sft(self) -> dict[str, Any]:
        return self.raw["sft"]

    @property
    def voting(self) -> dict[str, Any]:
        return self.raw["voting"]

    @property
    def chatbot(self) -> dict[str, Any]:
        return self.raw["chatbot"]

    @property
    def budget_colab_pro(self) -> dict[str, Any]:
        return self.raw["budget_colab_pro"]


def load_config(path: str | Path = "configs/default.yaml") -> ProjectConfig:
    """Load YAML configuration, falling back to stdlib parser if PyYAML is absent."""
    base = default_config_dict()
    cfg_path = Path(path)
    if not cfg_path.exists():
        return ProjectConfig(raw=base)
    text = cfg_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text) or {}
    except ImportError:
        loaded = _simple_yaml_parse(text)
    merged = _deep_merge(base, loaded)
    voting = merged.get("voting", {})
    if "benchmark_n_samples" in voting and "n_samples" not in (loaded.get("voting") or {}):
        voting["n_samples"] = voting["benchmark_n_samples"]
    return ProjectConfig(raw=merged)


def is_colab() -> bool:
    """Detect whether execution is running inside Google Colab."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    return Path("/content").exists() and ("google.colab" in os.environ.get("JPY_PARENT_PID", "") or Path("/content/drive").exists() or Path("/usr/local/lib/python3.10/dist-packages/google/colab").exists())


def resolve_data_root(cfg: ProjectConfig | None = None, repo_root: str | Path = ".") -> Path:
    """Resolve the active data directory, preferring fast local SSD on Colab."""
    if cfg is None:
        cfg = load_config()
    env_override = os.environ.get("DATAMATE_DATA_ROOT")
    if env_override:
        return Path(env_override)
    if is_colab():
        ssd_data = Path(cfg.paths["colab_work_root"]) / "data"
        if ssd_data.exists():
            return ssd_data
        drive_data = Path(cfg.paths["colab_drive_root"]) / "data"
        if drive_data.exists():
            return drive_data
    return Path(repo_root) / cfg.paths["local_data_root"]
