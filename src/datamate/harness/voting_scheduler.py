"""Coverage-first Anytime Voting Scheduler with atomic resumable checkpoints."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..benchmark.metrics import canonicalize_for_voting, score_single, validate_prediction_record
from .agent_loop import AttemptResult, TokenCounter, run_attempt
from .kernel import PersistentKernel
from .llm_client import ChatClient


def _vote_groups(attempts: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Apply §9 to table votes, including column-name matching and position fallback."""
    other: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    tables: List[List[Dict[str, Any]]] = []
    for att in attempts:
        rec = att.get("record") or {}
        key = canonicalize_for_voting(rec)
        if key is None:
            continue
        if rec["type"] != "table":
            other[key].append(rec)
            continue
        # Name/position fallback is not transitive. Never bridge conflicting
        # column orders through a third vote with unrelated headings.
        for group in tables:
            if all(score_single(rec, member)[0] == 1 for member in group):
                group.append(rec)
                break
        else:
            tables.append([rec])
    return sorted([*other.values(), *tables], key=len, reverse=True)


def should_early_stop(
    attempts: Sequence[Dict[str, Any]],
    min_count: int = 2,
    lead_margin: int = 2,
) -> bool:
    """Wald-inspired stopping rule: stop when leader has >= min_count and leads runner-up by >= lead_margin."""
    groups = _vote_groups(attempts)
    if not groups:
        return False
    leader_cnt = len(groups[0])
    runner_cnt = len(groups[1]) if len(groups) > 1 else 0
    return leader_cnt >= min_count and (leader_cnt - runner_cnt) >= lead_margin


def select_final_answer(
    attempts: Sequence[Dict[str, Any]],
    min_count: int = 2,
    lone_max_attempts: int = 2,
) -> Dict[str, Any]:
    """Select final §9 record from completed attempts, abstaining on ambiguity/ties."""
    groups = _vote_groups(attempts)
    if not groups:
        return {"type": "abstain"}
    leader_cnt = len(groups[0])
    runner_cnt = len(groups[1]) if len(groups) > 1 else 0
    if leader_cnt >= min_count and leader_cnt > runner_cnt:
        return dict(groups[0][0])
    if len(groups) == 1 and len(attempts) <= lone_max_attempts:
        return dict(groups[0][0])

    return {"type": "abstain"}


def _question_wave_priority(attempts: Sequence[Dict[str, Any]]) -> Tuple[int, int]:
    """Return (has_leader_flag, total_output_tokens) for wave >= 2 scheduling."""
    spent_tokens = sum(int(att.get("completion_tokens") or 0) for att in attempts)
    groups = _vote_groups(attempts)
    has_leader = int(bool(groups) and len(groups[0]) >= 2 and (len(groups) == 1 or len(groups[0]) > len(groups[1])))
    return has_leader, spent_tokens


class RunStore:
    """Thread-safe incremental attempts.jsonl & atomic submission.jsonl checkpoint store."""

    def __init__(
        self,
        run_dir: Path,
        drive_sync_dir: Optional[Path] = None,
        sync_every: int = 5,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.attempts_path = self.run_dir / "attempts.jsonl"
        self.submission_path = self.run_dir / "submission.jsonl"
        self.drive_sync_dir = Path(drive_sync_dir) if drive_sync_dir else None
        self.sync_every = max(1, int(sync_every))
        self._lock = threading.Lock()
        self._new_count = 0

        # Map (question_id, attempt_idx) -> attempt dict
        self.by_q: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        if self.attempts_path.is_file():
            for line in self.attempts_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    qid = str(obj["question_id"])
                    aidx = int(obj["attempt_idx"])
                    self.by_q[qid][aidx] = obj
                except Exception:
                    continue

    def get_attempts(self, qid: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [self.by_q[qid][k] for k in sorted(self.by_q.get(qid, {}))]

    def has_attempt(self, qid: str, attempt_idx: int) -> bool:
        with self._lock:
            return attempt_idx in self.by_q.get(qid, {})

    def record_attempt(
        self,
        attempt: Dict[str, Any],
        ordered_qids: Sequence[str],
        min_count: int = 2,
        lone_max_attempts: int = 2,
    ) -> None:
        qid = str(attempt["question_id"])
        aidx = int(attempt["attempt_idx"])
        with self._lock:
            self.by_q[qid][aidx] = attempt
            with self.attempts_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(attempt, ensure_ascii=False) + "\n")
            self._write_submission_locked(ordered_qids, min_count, lone_max_attempts)
            self._new_count += 1
            if self.drive_sync_dir is not None and self._new_count % self.sync_every == 0:
                self._sync_to_drive_locked()

    def write_submission(
        self,
        ordered_qids: Sequence[str],
        min_count: int = 2,
        lone_max_attempts: int = 2,
    ) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return self._write_submission_locked(ordered_qids, min_count, lone_max_attempts)

    def _write_submission_locked(
        self,
        ordered_qids: Sequence[str],
        min_count: int,
        lone_max_attempts: int,
    ) -> Dict[str, Dict[str, Any]]:
        preds: Dict[str, Dict[str, Any]] = {}
        tmp_path = self.run_dir / "submission.jsonl.tmp"
        lines: List[str] = []
        for qid in ordered_qids:
            atts = [self.by_q[qid][k] for k in sorted(self.by_q.get(qid, {}))]
            chosen = select_final_answer(atts, min_count=min_count, lone_max_attempts=lone_max_attempts)
            rec = {"id": qid, **chosen}
            ok, _ = validate_prediction_record(rec)
            if not ok:
                rec = {"id": qid, "type": "abstain"}
            preds[qid] = rec
            lines.append(json.dumps(rec, ensure_ascii=False))
        tmp_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        os.replace(tmp_path, self.submission_path)
        return preds

    def sync_to_drive(self) -> None:
        with self._lock:
            if self.drive_sync_dir is not None:
                self._sync_to_drive_locked()

    def _sync_to_drive_locked(self) -> None:
        assert self.drive_sync_dir is not None
        try:
            self.drive_sync_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("attempts.jsonl", "submission.jsonl", "report.json"):
                src = self.run_dir / fname
                if src.is_file():
                    shutil.copy2(src, self.drive_sync_dir / fname)
        except Exception:
            pass


@dataclass
class SchedulerConfig:
    max_votes: int = 4
    workers: int = 4
    min_count: int = 2
    lead_margin: int = 2
    lone_max_attempts: int = 2
    time_budget_sec: float = 0.0
    max_turns: int = 16
    max_output_tokens_per_turn: int = 6144
    max_continues: int = 3
    compact_trigger_tokens: int = 24000
    tool_output_token_limit: int = 2500
    kernel_timeout_sec: int = 90
    hard_stop_sec: int = 600
    kernel_mem_mb: int = 6144
    duckdb_mem_gb: int = 4
    max_output_chars: int = 20000
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: Optional[int] = 20
    enable_thinking: bool = True


class AnytimeVotingScheduler:
    """Runs coverage-first multi-wave attempts alternating Pandas and DuckDB kernels."""

    def __init__(
        self,
        client: ChatClient,
        run_store: RunStore,
        config: Optional[SchedulerConfig] = None,
        tokenizer: Optional[TokenCounter] = None,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.client = client
        self.store = run_store
        self.cfg = config or SchedulerConfig()
        self.tokenizer = tokenizer or TokenCounter()
        self.progress_cb = progress_cb

    def run(
        self,
        questions: List[Dict[str, Any]],
        rulebook_text: str,
        parquet_dirs_by_biz: Dict[str, Path],
        readmes_by_biz: Dict[str, str],
        catalogs_by_biz: Dict[str, str],
        calendar_path: Optional[Path] = None,
        raw_dirs_by_biz: Optional[Dict[str, Path]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        ordered_qids = [str(q["id"]) for q in questions]
        # Immediately write valid initial submission (abstain for unfinished questions)
        self.store.write_submission(
            ordered_qids,
            min_count=self.cfg.min_count,
            lone_max_attempts=self.cfg.lone_max_attempts,
        )

        start_ts = time.monotonic()
        deadline = (start_ts + self.cfg.time_budget_sec) if self.cfg.time_budget_sec > 0 else None

        for wave in range(self.cfg.max_votes):
            if deadline is not None and time.monotonic() >= deadline:
                break

            engine = "pandas" if wave % 2 == 0 else "duckdb"
            pending: List[Dict[str, Any]] = []
            for q in questions:
                qid = str(q["id"])
                atts = self.store.get_attempts(qid)
                if self.store.has_attempt(qid, wave):
                    continue
                if should_early_stop(atts, min_count=self.cfg.min_count, lead_margin=self.cfg.lead_margin):
                    continue
                pending.append(q)

            if not pending:
                continue

            if wave < 2:
                # Coverage waves: group strictly by business_id for maximal prefix cache hit
                pending.sort(key=lambda q: (str(q.get("business_id", "")), str(q.get("id", ""))))
            else:
                # Refinement waves: unresolved/tied before leading, cheapest spent_tokens first
                def _prio(q: Dict[str, Any]) -> Tuple[int, int, str, str]:
                    has_leader, spent = _question_wave_priority(self.store.get_attempts(str(q["id"])))
                    return (has_leader, spent, str(q.get("business_id", "")), str(q.get("id", "")))

                pending.sort(key=_prio)

            def _run_one(q: Dict[str, Any]) -> Dict[str, Any]:
                qid = str(q["id"])
                bid = str(q["business_id"])
                pq_dir = parquet_dirs_by_biz[bid]
                raw_dir = raw_dirs_by_biz.get(bid) if raw_dirs_by_biz else None
                work_dir = self.store.run_dir / "work" / f"{qid}_v{wave}"
                with PersistentKernel(
                    parquet_dir=pq_dir,
                    as_of_date=str(q["as_of_date"]),
                    engine=engine,
                    calendar_path=calendar_path,
                    work_dir=work_dir,
                    timeout_sec=self.cfg.kernel_timeout_sec,
                    hard_stop_sec=self.cfg.hard_stop_sec,
                    max_memory_mb=self.cfg.kernel_mem_mb,
                    duckdb_mem_gb=self.cfg.duckdb_mem_gb,
                    max_output_chars=self.cfg.max_output_chars,
                ) as kernel:
                    res: AttemptResult = run_attempt(
                        client=self.client,
                        kernel=kernel,
                        rulebook_text=rulebook_text,
                        biz_readme=readmes_by_biz.get(bid, ""),
                        catalog_md=catalogs_by_biz.get(bid, ""),
                        question_rec=q,
                        attempt_idx=wave,
                        engine=engine,
                        max_turns=self.cfg.max_turns,
                        max_output_tokens_per_turn=self.cfg.max_output_tokens_per_turn,
                        max_continues=self.cfg.max_continues,
                        compact_trigger_tokens=self.cfg.compact_trigger_tokens,
                        tool_output_token_limit=self.cfg.tool_output_token_limit,
                        temperature=self.cfg.temperature,
                        top_p=self.cfg.top_p,
                        top_k=self.cfg.top_k,
                        enable_thinking=self.cfg.enable_thinking,
                        tokenizer=self.tokenizer,
                        biz_dir=raw_dir,
                    )
                    return res.to_dict()

            max_workers = max(1, min(self.cfg.workers, len(pending)))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {}
                for q in pending:
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    fut = pool.submit(_run_one, q)
                    futures[fut] = q

                for fut in as_completed(futures):
                    q = futures[fut]
                    try:
                        att_dict = fut.result()
                    except Exception as exc:
                        att_dict = {
                            "question_id": str(q["id"]),
                            "business_id": str(q["business_id"]),
                            "attempt_idx": wave,
                            "engine": engine,
                            "ok": False,
                            "record": {"type": "abstain"},
                            "turns": 0,
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "cached_tokens": 0,
                            "elapsed_sec": 0.0,
                            "error": f"scheduler_worker_error: {exc}",
                            "trace": [],
                        }
                    self.store.record_attempt(
                        att_dict,
                        ordered_qids=ordered_qids,
                        min_count=self.cfg.min_count,
                        lone_max_attempts=self.cfg.lone_max_attempts,
                    )
                    if self.progress_cb is not None:
                        self.progress_cb(att_dict)

        preds = self.store.write_submission(
            ordered_qids,
            min_count=self.cfg.min_count,
            lone_max_attempts=self.cfg.lone_max_attempts,
        )
        self.store.sync_to_drive()
        return preds
