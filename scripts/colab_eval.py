"""Colab evaluation runner: Align -> Anytime Voting Scheduler -> Metrics -> Drive sync."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datamate.benchmark.metrics import evaluate_predictions
from datamate.config import load_config
from datamate.harness.agent_loop import TokenCounter
from datamate.harness.align import align_business_labels
from datamate.harness.llm_client import OpenAIChatClient
from datamate.harness.voting_scheduler import AnytimeVotingScheduler, RunStore, SchedulerConfig
from scripts.colab_serve import detect_gpu_profile


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _resolve_split_inputs(work_root: Path, split: str) -> Dict[str, Any]:
    if split in {"val_smoke", "val", "train_sub"}:
        q_file = {
            "val_smoke": work_root / "artifacts/splits/val_smoke_questions.jsonl",
            "val": work_root / "artifacts/splits/val_questions.jsonl",
            "train_sub": work_root / "artifacts/splits/train_questions.jsonl",
        }[split]
        data_split = "train"
    elif split == "public_test":
        q_file = work_root / "data/public_test/questions.jsonl"
        data_split = "public_test"
    else:
        raise ValueError(f"Unsupported split: {split}")

    split_data_dir = work_root / "data" / data_split
    pq_split_dir = work_root / "artifacts" / "parquet" / data_split
    answers_file = split_data_dir / "answers.jsonl"
    return {
        "questions": _load_jsonl(q_file),
        "rulebook": (split_data_dir / "rulebook.md").read_text(encoding="utf-8"),
        "calendar_path": split_data_dir / "calendar.csv",
        "answers": _load_jsonl(answers_file) if answers_file.is_file() else None,
        "parquet_split_dir": pq_split_dir,
        "raw_split_dir": split_data_dir / "data",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DataMate Fuho-style harness evaluation on Colab.")
    parser.add_argument("--split", default="val_smoke", choices=["val_smoke", "val", "train_sub", "public_test"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--work-root", type=Path, default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--profile", default="auto", choices=["auto", "l4_fp8", "a100_bf16"])
    parser.add_argument("--max-votes", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--time-budget-min", type=float, default=0.0)
    parser.add_argument("--skip-align", action="store_true")
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config()
    work_root = args.work_root
    if work_root is None:
        colab_work = Path(cfg.paths["colab_work_root"])
        work_root = colab_work if (colab_work / "artifacts/parquet").is_dir() else Path(".").resolve()

    _, auto_prof = detect_gpu_profile()
    prof_name = auto_prof if args.profile == "auto" else args.profile
    prof = cfg.serving["profiles"][prof_name]
    hcfg = cfg.harness

    model = args.model or cfg.model["name"]
    max_votes = args.max_votes or (
        int(hcfg["smoke_max_votes"]) if args.split == "val_smoke" else int(hcfg["val_max_votes"])
    )
    workers = args.workers or int(prof["workers"])

    inputs = _resolve_split_inputs(work_root, args.split)
    questions: List[Dict[str, Any]] = inputs["questions"]
    pq_split_dir: Path = inputs["parquet_split_dir"]
    raw_split_dir: Path = inputs["raw_split_dir"]

    biz_ids = sorted({str(q["business_id"]) for q in questions})
    parquet_dirs_by_biz = {b: pq_split_dir / b for b in biz_ids}
    raw_dirs_by_biz = {b: raw_split_dir / b for b in biz_ids if (raw_split_dir / b).is_dir()}

    client = OpenAIChatClient(base_url=args.base_url, model=model, timeout=300.0)
    readmes_by_biz: Dict[str, str] = {}
    catalogs_by_biz: Dict[str, str] = {}

    try:
        for b in biz_ids:
            b_pq = parquet_dirs_by_biz[b]
            readme_p = b_pq / "README.md"
            if not readme_p.is_file() and b in raw_dirs_by_biz:
                readme_p = raw_dirs_by_biz[b] / "README.md"
            readmes_by_biz[b] = readme_p.read_text(encoding="utf-8") if readme_p.is_file() else ""

            if args.skip_align:
                cat_p = b_pq / "aligned_catalog.md"
                if not cat_p.is_file():
                    cat_p = b_pq / "catalog.md"
                catalogs_by_biz[b] = cat_p.read_text(encoding="utf-8")
            else:
                aligned_p = align_business_labels(
                    client=client,
                    parquet_dir=b_pq,
                    rulebook_text=inputs["rulebook"],
                    readings=int(hcfg["align_readings"]),
                    early_stop=int(hcfg["align_early_stop"]),
                    biz_dir=raw_dirs_by_biz.get(b),
                )
                catalogs_by_biz[b] = aligned_p.read_text(encoding="utf-8")

        run_dir = work_root / "runs" / args.run_id
        drive_root = Path(cfg.paths["colab_drive_root"])
        drive_sync_dir = (drive_root / "runs" / args.run_id) if drive_root.is_dir() else None

        store = RunStore(run_dir=run_dir, drive_sync_dir=drive_sync_dir, sync_every=5)
        scfg = SchedulerConfig(
            max_votes=max_votes,
            workers=workers,
            min_count=int(hcfg["vote_min_count"]),
            lead_margin=int(hcfg["vote_lead_margin"]),
            lone_max_attempts=int(hcfg["lone_max_attempts"]),
            time_budget_sec=float(args.time_budget_min) * 60.0,
            max_turns=int(hcfg["max_turns"]),
            max_output_tokens_per_turn=int(hcfg["max_output_tokens_per_turn"]),
            max_continues=int(hcfg["max_continues"]),
            compact_trigger_tokens=int(prof["compact_trigger_tokens"]),
            tool_output_token_limit=int(hcfg["tool_output_token_limit"]),
            kernel_timeout_sec=int(hcfg["kernel_timeout_sec"]),
            hard_stop_sec=int(hcfg["hard_stop_sec"]),
            kernel_mem_mb=int(prof["kernel_mem_mb"]),
            duckdb_mem_gb=int(prof["duckdb_mem_gb"]),
            max_output_chars=int(hcfg["max_output_chars"]),
            temperature=float(hcfg["sampling"]["temperature"]),
            top_p=float(hcfg["sampling"]["top_p"]),
            top_k=int(hcfg["sampling"]["top_k"]),
            enable_thinking=bool(cfg.model.get("enable_thinking", True)),
        )

        done_cnt = 0
        t_start = time.monotonic()

        def _on_progress(att: Dict[str, Any]) -> None:
            nonlocal done_cnt
            done_cnt += 1
            if done_cnt % 10 == 0:
                elapsed = time.monotonic() - t_start
                print(
                    f"[PROGRESS] {done_cnt} attempts in {elapsed:.1f}s | last={att['question_id']} v{att['attempt_idx']} ok={att['ok']} cached={att['cached_tokens']}/{att['prompt_tokens']}"
                )
                sys.stdout.flush()

        scheduler = AnytimeVotingScheduler(
            client=client,
            run_store=store,
            config=scfg,
            tokenizer=TokenCounter(args.tokenizer_json),
            progress_cb=_on_progress,
        )
        preds = scheduler.run(
            questions=questions,
            rulebook_text=inputs["rulebook"],
            parquet_dirs_by_biz=parquet_dirs_by_biz,
            readmes_by_biz=readmes_by_biz,
            catalogs_by_biz=catalogs_by_biz,
            calendar_path=inputs["calendar_path"],
            raw_dirs_by_biz=raw_dirs_by_biz,
        )

        report: Dict[str, Any] = {
            "run_id": args.run_id,
            "split": args.split,
            "model": model,
            "profile": prof_name,
            "max_votes": max_votes,
            "workers": workers,
            "questions_total": len(questions),
        }
        if inputs["answers"] is not None:
            q_by_id = {str(q["id"]): q for q in questions}
            golds = [g for g in inputs["answers"] if str(g["id"]) in q_by_id]
            report["evaluation"] = evaluate_predictions(preds, golds, q_by_id)

        report_path = run_dir / "report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        store.sync_to_drive()
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()
