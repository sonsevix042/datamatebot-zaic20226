"""Start vLLM (or optional SGLang) server on Google Colab GPU with auto-detected L4/A100 profile."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datamate.config import load_config
from datamate.harness.llm_client import OpenAIChatClient
from datamate.harness.prompts import TOOL_SCHEMAS


def detect_gpu_profile() -> tuple[str, str]:
    """Inspect `nvidia-smi` and choose `l4_fp8` or `a100_bf16`."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
    except Exception:
        return "UNKNOWN", "l4_fp8"
    first = out.splitlines()[0].strip() if out else "UNKNOWN"
    up = first.upper()
    if "A100" in up or "H100" in up:
        return first, "a100_bf16"
    if "L4" in up:
        return first, "l4_fp8"
    print(f"[WARN] GPU '{first}' không phải L4/A100 — dùng fallback profile l4_fp8.", file=sys.stderr)
    return first, "l4_fp8"


def _probe_vllm_serve_help(base_cmd: list[str]) -> str:
    try:
        return subprocess.check_output([*base_cmd, "--help"], text=True, stderr=subprocess.STDOUT, timeout=20)
    except Exception:
        return ""


def build_serve_command(
    backend: str,
    model: str,
    host: str,
    port: int,
    prof: dict,
) -> list[str]:
    quant = prof.get("quantization")
    kv_dtype = prof.get("kv_cache_dtype", "auto")
    max_len = int(prof.get("max_model_len", 32768))
    mem_util = float(prof.get("gpu_memory_utilization", 0.90))
    max_seqs = int(prof.get("max_num_seqs", 8))

    if backend == "vllm":
        vllm_bin = shutil.which("vllm")
        if vllm_bin:
            base = [vllm_bin, "serve"]
            cmd = [vllm_bin, "serve", model]
        else:
            base = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
            cmd = [*base, "--model", model]

        cmd.extend(
            [
                "--host",
                host,
                "--port",
                str(port),
                "--max-model-len",
                str(max_len),
                "--gpu-memory-utilization",
                str(mem_util),
                "--max-num-seqs",
                str(max_seqs),
                "--enable-prefix-caching",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "qwen3_coder",
                "--reasoning-parser",
                "qwen3",
            ]
        )
        if quant:
            cmd.extend(["--quantization", str(quant)])
        if kv_dtype and kv_dtype != "auto":
            cmd.extend(["--kv-cache-dtype", str(kv_dtype)])

        help_txt = _probe_vllm_serve_help(base)
        if "--mamba-cache-mode" in help_txt:
            cmd.extend(["--mamba-cache-mode", "align"])
        if "--language-model-only" in help_txt:
            cmd.append("--language-model-only")
        return cmd

    if backend == "sglang":
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--served-model-name",
            model,
            "--host",
            host,
            "--port",
            str(port),
            "--context-length",
            str(max_len),
            "--mem-fraction-static",
            str(mem_util),
            "--max-running-requests",
            str(max_seqs),
            "--reasoning-parser",
            "qwen3",
            "--tool-call-parser",
            "qwen3_coder",
        ]
        if quant:
            cmd.extend(["--quantization", str(quant)])
        if kv_dtype == "fp8":
            cmd.extend(["--kv-cache-dtype", "fp8_e4m3"])
        return cmd

    raise ValueError(f"Unsupported backend: {backend}")


def probe_server(base_url: str, model: str) -> None:
    client = OpenAIChatClient(base_url=base_url, model=model, timeout=120.0)
    try:
        models_info = client.probe()
        print(f"[PROBE] /v1/models ok: {json.dumps(models_info, ensure_ascii=False)[:300]}")
        resp = client.chat(
            messages=[
                {"role": "system", "content": "Bạn là trợ lý phân tích dữ liệu."},
                {"role": "user", "content": "Hãy dùng tool python để in 2 + 2."},
            ],
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=512,
            enable_thinking=True,
        )
        print(
            json.dumps(
                {
                    "finish_reason": resp.finish_reason,
                    "has_reasoning_content": bool(resp.reasoning_content),
                    "tool_calls": [tc.name for tc in resp.tool_calls],
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                },
                ensure_ascii=False,
            )
        )
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch vLLM/SGLang server on Colab GPU and probe tool/reasoning.")
    parser.add_argument("--backend", default=None, choices=["vllm", "sglang"])
    parser.add_argument("--profile", default="auto", choices=["auto", "l4_fp8", "a100_bf16"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-file", type=Path, default=Path("/content/work/server.log"))
    parser.add_argument("--wait-sec", type=int, default=720)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    serving = cfg.serving
    backend = args.backend or serving.get("default_backend", "vllm")
    model = args.model or cfg.model["name"]
    host = serving.get("host", "127.0.0.1")
    port = args.port or int(serving.get("port", 8000))

    gpu_name, auto_prof = detect_gpu_profile()
    prof_name = auto_prof if args.profile == "auto" else args.profile
    prof = serving["profiles"][prof_name]

    base_url = f"http://{host}:{port}/v1"
    if args.probe_only:
        probe_server(base_url, model)
        return

    cmd = build_serve_command(backend, model, host, port, prof)
    print(f"GPU: {gpu_name} | Profile: {prof_name} | Backend: {backend}")
    print(f"Command: {' '.join(cmd)}")
    if args.dry_run:
        return

    args.log_file.parent.mkdir(parents=True, exist_ok=True)
    log_f = args.log_file.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"Started server PID={proc.pid}, log={args.log_file}")

    deadline = time.monotonic() + args.wait_sec
    client = OpenAIChatClient(base_url=base_url, model=model, timeout=15.0)
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = args.log_file.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"Server exited early (code={proc.returncode}):\n{tail}")
            try:
                client.probe()
                print("Server is ready!")
                break
            except Exception:
                time.sleep(3)
        else:
            raise TimeoutError(f"Server did not become healthy within {args.wait_sec}s")
    finally:
        client.close()

    probe_server(base_url, model)


if __name__ == "__main__":
    main()
