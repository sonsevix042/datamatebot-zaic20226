"""Local Windows helper for Antigravity CLI (agy) to operate Colab via `colab-cli`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import List


def _run_colab(args: List[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = ["colab", *args]
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, env=env, text=True, encoding="utf-8", errors="replace", check=check)


def _run_local_py(script_args: List[str]) -> None:
    cmd = [sys.executable, "-X", "utf8", *script_args]
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def cmd_setup(args: argparse.Namespace) -> None:
    sess = args.session
    res = subprocess.run(
        ["colab", "status", "-s", sess],
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        _run_colab(["new", "-s", sess, "--gpu", args.gpu])

    if not args.skip_pack:
        _run_local_py(["scripts/pack_for_colab.py", "--with-parquet"])

    code_tar = Path("artifacts/colab_bundle/datamate_code.tar.gz")
    pq_tar = Path("artifacts/colab_bundle/datamate_parquet_data.tar.gz")
    _run_colab(["upload", "-s", sess, str(code_tar), "/content/datamate_code.tar.gz"])
    if pq_tar.is_file():
        _run_colab(["upload", "-s", sess, str(pq_tar), "/content/datamate_parquet_data.tar.gz"])

    unpack_py = (
        "import os, subprocess\n"
        "os.makedirs('/content/work', exist_ok=True)\n"
        "subprocess.run(['tar', '-xzf', '/content/datamate_code.tar.gz', '-C', '/content/work'], check=True)\n"
        "if os.path.exists('/content/datamate_parquet_data.tar.gz'):\n"
        "    subprocess.run(['tar', '-xzf', '/content/datamate_parquet_data.tar.gz', '-C', '/content/work'], check=True)\n"
        "print('Unpacked into /content/work')\n"
    )
    subprocess.run(
        ["colab", "exec", "-s", sess],
        input=unpack_py,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=True,
    )
    if not args.skip_install:
        install_py = (
            "import subprocess\n"
            "subprocess.run(['uv', 'pip', 'install', '--system', '-r', '/content/work/requirements-vllm.txt'], check=True)\n"
            "subprocess.run(['uv', 'pip', 'install', '--system', '--no-deps', '-e', '/content/work'], check=True)\n"
        )
        subprocess.run(
            ["colab", "exec", "-s", sess],
            input=install_py,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            check=True,
        )


def cmd_sync_code(args: argparse.Namespace) -> None:
    _run_local_py(["scripts/pack_for_colab.py", "--code-only"])
    _run_colab(["upload", "-s", args.session, "artifacts/colab_bundle/datamate_code.tar.gz", "/content/datamate_code.tar.gz"])
    unpack_py = (
        "import os, subprocess\n"
        "os.makedirs('/content/work', exist_ok=True)\n"
        "subprocess.run(['tar', '-xzf', '/content/datamate_code.tar.gz', '-C', '/content/work'], check=True)\n"
        "print('Code synced to /content/work')\n"
    )
    subprocess.run(
        ["colab", "exec", "-s", args.session],
        input=unpack_py,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=True,
    )


def cmd_pull_run(args: argparse.Namespace) -> None:
    out_dir = Path("logs/runs") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    remote_base = f"/content/work/runs/{args.run_id}"
    for fname in ("attempts.jsonl", "submission.jsonl", "report.json"):
        _run_colab(["download", "-s", args.session, f"{remote_base}/{fname}", str(out_dir / fname)], check=False)

    attempts = out_dir / "attempts.jsonl"
    if attempts.is_file():
        q_arg = ["--questions", str(args.questions)] if args.questions and args.questions.is_file() else []
        _run_local_py(["scripts/audit_disagreements.py", "--attempts", str(attempts), *q_arg])


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Colab CLI orchestrator for Antigravity CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser("setup", help="Provision Colab GPU (L4 default), upload bundles, unpack & install.")
    p_setup.add_argument("--session", default="datamate-eval")
    p_setup.add_argument("--gpu", default="L4", choices=["L4", "A100", "T4"])
    p_setup.add_argument("--skip-pack", action="store_true")
    p_setup.add_argument("--skip-install", action="store_true")
    p_setup.set_defaults(func=cmd_setup)

    p_sync = sub.add_parser("sync-code", help="Repack and upload only datamate_code.tar.gz.")
    p_sync.add_argument("--session", default="datamate-eval")
    p_sync.set_defaults(func=cmd_sync_code)

    p_pull = sub.add_parser("pull-run", help="Download run outputs and generate disagreement audit.")
    p_pull.add_argument("--session", default="datamate-eval")
    p_pull.add_argument("--run-id", required=True)
    p_pull.add_argument("--questions", type=Path, default=Path("artifacts/splits/val_smoke_questions.jsonl"))
    p_pull.set_defaults(func=cmd_pull_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
