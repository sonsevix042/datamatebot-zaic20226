"""Persistent Python/DuckDB sandbox kernel with JSON-line RPC over stdio.

Supports both Linux/Colab and Windows local execution, making it reusable for
both the Benchmark Agent Loop and the Streamlit Chatbot.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import io
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..benchmark.metrics import validate_prediction_record
from ..core.runner import _build_sandbox_env
from ..core.vn_utils import (
    normalize_for_match,
    normalize_vi_text,
    parse_qty_and_unit,
    parse_vn_date,
    parse_vn_datetime,
    parse_vn_number,
    round_half_up,
    round_half_up_int,
)

DEFAULT_MAX_OUTPUT_CHARS = 20000

_DMY_SLASH_RE = re.compile(r"^\s*(\d{1,2})/(\d{1,2})/(\d{4})\s*$")
_MY_SLASH_RE = re.compile(r"^\s*(\d{1,2})/(\d{4})\s*$")
_THANG_YM_RE = re.compile(r"^\s*(?:tháng|thang|t)\s*(\d{1,2})\s*[/\-]\s*(\d{4})\s*$", re.I)
_THANG_NAM_RE = re.compile(r"^\s*(?:tháng|thang)\s*(\d{1,2})\s*(?:năm|nam)\s*(\d{4})\s*$", re.I)
_ISO_YMD_RE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})\s*$")
_ISO_YM_RE = re.compile(r"^\s*(\d{4})-(\d{2})\s*$")
_PLAIN_ASCII_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SQL_TOKEN_RE = re.compile(
    r"""
    '(?:''|[^'])*'            | # single-quoted SQL string literal
    "(?:""|[^"])*"            | # double-quoted SQL identifier
    `(?:``|[^`])*`            | # MySQL-style backtick identifier
    --[^\n]*                  | # single-line SQL comment
    /\*[\s\S]*?\*/              # block SQL comment
    """,
    re.VERBOSE,
)


def _detect_date_like_string(value: str) -> Optional[str]:
    """Return canonical ISO date/month if `value` is a standalone month or calendar date."""
    s = value.strip()
    if not s:
        return None
    m_iso_ymd = _ISO_YMD_RE.match(s)
    if m_iso_ymd:
        y, mo, d = int(m_iso_ymd.group(1)), int(m_iso_ymd.group(2)), int(m_iso_ymd.group(3))
        if 1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
        return None
    m_iso_ym = _ISO_YM_RE.match(s)
    if m_iso_ym:
        y, mo = int(m_iso_ym.group(1)), int(m_iso_ym.group(2))
        if 1900 <= y <= 2100 and 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}"
        return None
    m_dmy = _DMY_SLASH_RE.match(s)
    if m_dmy:
        d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if 1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
        return None
    m_my = _MY_SLASH_RE.match(s) or _THANG_YM_RE.match(s) or _THANG_NAM_RE.match(s)
    if m_my:
        mo, y = int(m_my.group(1)), int(m_my.group(2))
        if 1900 <= y <= 2100 and 1 <= mo <= 12:
            return f"{y:04d}-{mo:02d}"
        return None
    return None


def _rewrite_duckdb_sql(sql: str, known_columns: Sequence[str], known_tables: Sequence[str] = ()) -> str:
    """Safely convert backtick identifiers and auto-quote unquoted Vietnamese/spaced column names.

    Never modifies single-quoted string literals, already double-quoted identifiers, or comments.
    Only quotes identifiers that genuinely need quoting in DuckDB (non-ASCII, spaces, punctuation).
    """
    if not sql or not sql.strip():
        return sql

    special_idents = sorted(
        {
            str(name)
            for name in list(known_columns) + list(known_tables)
            if name and not _PLAIN_ASCII_IDENT_RE.match(str(name))
        },
        key=lambda s: (-len(s), s),
    )

    ident_re: Optional[re.Pattern[str]] = None
    if special_idents:
        pattern = "|".join(re.escape(name) for name in special_idents)
        ident_re = re.compile(rf"(?<!\w)(?:{pattern})(?!\w)")

    def _quote_chunk(chunk: str) -> str:
        if ident_re is None or not chunk:
            return chunk

        def _repl(m: re.Match[str]) -> str:
            matched = m.group(0)
            # If identifier ends with '.' (e.g. 'No.'), don't match when followed by an identifier/quote
            if matched.endswith("."):
                end_pos = m.end()
                if end_pos < len(chunk) and (chunk[end_pos].isalnum() or chunk[end_pos] in ('_', '"')):
                    return matched
            escaped = matched.replace('"', '""')
            return f'"{escaped}"'

        return ident_re.sub(_repl, chunk)

    parts: List[str] = []
    last = 0
    for m in _SQL_TOKEN_RE.finditer(sql):
        if m.start() > last:
            parts.append(_quote_chunk(sql[last : m.start()]))
        tok = m.group(0)
        if tok.startswith("`") and tok.endswith("`") and len(tok) >= 2:
            inner = tok[1:-1].replace("``", "`").replace('"', '""')
            parts.append(f'"{inner}"')
        else:
            parts.append(tok)
        last = m.end()
    if last < len(sql):
        parts.append(_quote_chunk(sql[last:]))
    return "".join(parts)


@dataclass
class KernelExecResult:
    ok: bool
    output: str
    error: str
    timed_out: bool = False
    elapsed_sec: float = 0.0


def _clip_output(text: str, max_chars: int = DEFAULT_MAX_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    half = max(100, max_chars // 2 - 40)
    omitted = len(text) - 2 * half
    return f"{text[:half]}\n... [truncated {omitted} chars] ...\n{text[-half:]}"


def _normalize_submit_args(answer_type: str, answer: Any, reason: Optional[str]) -> Tuple[str, Any, Optional[str]]:
    rtype = str(answer_type or "").strip().lower()
    ans = answer
    if rtype in {"unanswerable", "abstain"}:
        return rtype, None, (str(reason) if reason is not None else None)

    # Unwrap JSON-stringified non-string/non-date answers
    if rtype not in {"string", "date"} and isinstance(ans, str):
        raw_s = ans.strip()
        try:
            ans = json.loads(raw_s)
        except Exception:
            pass

    if rtype == "boolean" and isinstance(ans, str):
        low = ans.strip().lower()
        if low in {"true", "1", "có", "yes"}:
            ans = True
        elif low in {"false", "0", "không", "no"}:
            ans = False

    if rtype == "date" and isinstance(ans, str):
        iso = _detect_date_like_string(ans)
        if iso is not None:
            ans = iso

    return rtype, ans, (str(reason) if reason is not None else None)


def _soft_warning_for_record(rec: Dict[str, Any]) -> Optional[str]:
    rtype = rec.get("type")
    ans = rec.get("answer")
    if rtype == "table" and isinstance(ans, dict) and len(ans.get("rows", [])) == 0:
        return "Cảnh báo mềm: bảng kết quả có 0 dòng (rows=[]). Nếu đúng là 0 dòng thì gọi lại submit_answer một lần nữa để xác nhận; nếu sai hãy kiểm tra lại bộ lọc."
    if rtype == "list" and isinstance(ans, list) and len(ans) == 0:
        return "Cảnh báo mềm: danh sách kết quả đang rỗng ([]). Nếu chắc chắn đúng hãy gọi lại submit_answer để xác nhận."
    if rtype == "number" and isinstance(ans, (int, float)) and ans == 0:
        return "Cảnh báo mềm: kết quả số bằng 0. Hãy kiểm tra Rulebook §7 (không có dữ liệu -> unanswerable, khác với 0). Nếu chắc chắn bằng 0, gọi lại submit_answer để xác nhận."
    if rtype == "string" and isinstance(ans, str):
        iso_hint = _detect_date_like_string(ans)
        if iso_hint is not None:
            return (
                f"Cảnh báo mềm: giá trị {ans!r} là một mốc tháng/ngày nhưng đang nộp với type='string'. "
                f"Theo Rulebook §9, câu hỏi 'tháng nào...' / 'ngày nào...' PHẢI dùng type='date' "
                f"với định dạng ISO '{iso_hint}' (KHÔNG dùng type='string'). "
                f"Hãy gọi lại submit_answer(type='date', answer='{iso_hint}'); "
                f"chỉ gọi lại type='string' nếu chắc chắn câu hỏi yêu cầu chuỗi văn bản."
            )
    if rtype == "number" and isinstance(ans, float) and not ans.is_integer() and abs(ans) >= 1000:
        return "Cảnh báo mềm: số lớn (>=1000) còn phần thập phân lẻ — nếu đây là số tiền VND, Rulebook §9 yêu cầu làm tròn nguyên bằng round_half_up_int(). Gọi lại submit_answer nếu bạn chắc chắn giữ nguyên."
    return None


def _safe_identifier(stem: str, used: set[str]) -> str:
    ident = re.sub(r"[^a-zA-Z0-9_]", "_", stem)
    if not ident or ident[0].isdigit():
        ident = f"tbl_{ident}"
    cand = ident
    idx = 2
    while cand in used:
        cand = f"{ident}_{idx}"
        idx += 1
    used.add(cand)
    return cand


def _freeze_clock(as_of_date: str) -> dt.date:
    frozen_d = dt.date.fromisoformat(as_of_date)
    frozen_dt = dt.datetime(frozen_d.year, frozen_d.month, frozen_d.day, 23, 59, 59)

    class _FrozenDate(dt.date):
        @classmethod
        def today(cls) -> "_FrozenDate":
            return cls(frozen_d.year, frozen_d.month, frozen_d.day)

    class _FrozenDatetime(dt.datetime):
        @classmethod
        def today(cls) -> "_FrozenDatetime":
            return cls(frozen_dt.year, frozen_dt.month, frozen_dt.day, frozen_dt.hour, frozen_dt.minute, frozen_dt.second)

        @classmethod
        def now(cls, tz: Any = None) -> "_FrozenDatetime":
            return cls(frozen_dt.year, frozen_dt.month, frozen_dt.day, frozen_dt.hour, frozen_dt.minute, frozen_dt.second, tzinfo=tz)

        @classmethod
        def utcnow(cls) -> "_FrozenDatetime":
            return cls(frozen_dt.year, frozen_dt.month, frozen_dt.day, frozen_dt.hour, frozen_dt.minute, frozen_dt.second)

    dt.date = _FrozenDate  # type: ignore[misc]
    dt.datetime = _FrozenDatetime  # type: ignore[misc]
    return frozen_d


class PersistentKernel:
    """Manages a persistent Python/DuckDB kernel subprocess over JSON-line stdio."""

    def __init__(
        self,
        parquet_dir: Path,
        as_of_date: str,
        engine: str = "pandas",
        calendar_path: Optional[Path] = None,
        work_dir: Optional[Path] = None,
        timeout_sec: int = 90,
        hard_stop_sec: int = 600,
        max_memory_mb: int = 6144,
        duckdb_mem_gb: int = 4,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self.parquet_dir = Path(parquet_dir).resolve()
        self.as_of_date = as_of_date
        self.engine = engine.lower()
        if self.engine not in {"pandas", "duckdb"}:
            raise ValueError(f"Engine không hợp lệ: {engine}")
        self.calendar_path = Path(calendar_path).resolve() if calendar_path else None
        self._owns_work_dir = work_dir is None
        self.work_dir = Path(work_dir).resolve() if work_dir else Path(tempfile.mkdtemp(prefix="dm_kernel_")).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_sec = int(timeout_sec)
        self.hard_stop_sec = int(hard_stop_sec)
        self.max_memory_mb = int(max_memory_mb)
        self.duckdb_mem_gb = int(duckdb_mem_gb)
        self.max_output_chars = int(max_output_chars)

        self._proc: Optional[subprocess.Popen[str]] = None
        self._reader_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self._confirmed_warnings: set[str] = set()
        self.final_answer_path = self.work_dir / "final_answer.json"
        self.submitted_record: Optional[Dict[str, Any]] = None

    def __enter__(self) -> "PersistentKernel":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        tmp_dir = self.work_dir / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        src_root = Path(__file__).resolve().parents[2]
        env = _build_sandbox_env(src_root, str(tmp_dir))

        cmd = [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "datamate.harness.kernel",
            "--worker",
            "--parquet-dir",
            str(self.parquet_dir),
            "--work-dir",
            str(self.work_dir),
            "--as-of-date",
            self.as_of_date,
            "--engine",
            self.engine,
            "--timeout-sec",
            str(self.timeout_sec),
            "--hard-stop-sec",
            str(self.hard_stop_sec),
            "--max-memory-mb",
            str(self.max_memory_mb),
            "--duckdb-mem-gb",
            str(self.duckdb_mem_gb),
            "--max-output-chars",
            str(self.max_output_chars),
        ]
        if self.calendar_path is not None:
            cmd.extend(["--calendar-path", str(self.calendar_path)])

        self._reader_q = queue.Queue()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(self.work_dir),
            env=env,
            bufsize=1,
        )

        def _pump_stdout() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            try:
                for line in self._proc.stdout:
                    self._reader_q.put(line)
            finally:
                self._reader_q.put(None)

        self._reader_thread = threading.Thread(target=_pump_stdout, daemon=True)
        self._reader_thread.start()

        # Wait for worker ready handshake
        ready_line = self._readline_with_timeout(timeout=30.0)
        if not ready_line:
            stderr_txt = self._drain_stderr()
            self.close()
            raise RuntimeError(f"Kernel worker failed to start: {stderr_txt}")
        msg = json.loads(ready_line)
        if not msg.get("ready"):
            raise RuntimeError(f"Unexpected kernel handshake: {msg}")

    def _drain_stderr(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            return self._proc.stderr.read()
        except Exception:
            return ""

    def _readline_with_timeout(self, timeout: float) -> Optional[str]:
        try:
            return self._reader_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def execute(self, code: str, timeout_sec: Optional[int] = None) -> KernelExecResult:
        t0 = time.perf_counter()
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None

        t_limit = int(timeout_sec or self.timeout_sec)
        payload = json.dumps({"op": "exec", "code": code, "timeout_sec": t_limit}, ensure_ascii=False)
        try:
            self._proc.stdin.write(payload + "\n")
            self._proc.stdin.flush()
        except Exception as exc:
            return KernelExecResult(False, "", f"Lỗi gửi lệnh tới kernel: {exc}", elapsed_sec=time.perf_counter() - t0)

        grace = 2.0 if hasattr(signal, "SIGALRM") else 0.25
        line = self._readline_with_timeout(timeout=float(t_limit) + grace)
        if line is None:
            # Hard kill wedged worker and allow clean restart on next execute()
            try:
                self._proc.kill()
            except Exception:
                pass
            self._proc = None
            return KernelExecResult(
                ok=False,
                output="",
                error=f"TimeoutExpired after {t_limit}s",
                timed_out=True,
                elapsed_sec=time.perf_counter() - t0,
            )

        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            return KernelExecResult(
                ok=False,
                output="",
                error=f"Kernel protocol error ({exc}): {line[:400]}",
                elapsed_sec=time.perf_counter() - t0,
            )

        return KernelExecResult(
            ok=bool(resp.get("ok")),
            output=str(resp.get("output", "")),
            error=str(resp.get("error", "")),
            timed_out=bool(resp.get("timed_out", False)),
            elapsed_sec=time.perf_counter() - t0,
        )

    def submit_answer(
        self,
        answer_type: str,
        answer: Any = None,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        rtype, ans, clean_reason = _normalize_submit_args(answer_type, answer, reason)
        rec: Dict[str, Any] = {"type": rtype}
        if rtype == "unanswerable":
            if clean_reason:
                rec["reason"] = clean_reason
        elif rtype != "abstain":
            rec["answer"] = ans

        ok, msg = validate_prediction_record(rec)
        if not ok:
            return {"accepted": False, "error": f"Sai format §9 ({msg}): {rec}"}

        soft_warn = _soft_warning_for_record(rec)
        sig = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        if soft_warn and sig not in self._confirmed_warnings:
            self._confirmed_warnings.add(sig)
            return {"accepted": False, "soft_warning": soft_warn, "pending_record": rec}

        self.submitted_record = rec
        self.final_answer_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"accepted": True, "record": rec}

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

        duck_tmp = self.work_dir / "duckdb_tmp"
        if duck_tmp.exists():
            shutil.rmtree(duck_tmp, ignore_errors=True)
        if self._owns_work_dir and self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)


# ----------------------------------------------------------------------
# Worker subprocess entrypoint
# ----------------------------------------------------------------------
def _format_cell_traceback(exc: BaseException) -> str:
    tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    filtered: List[str] = []
    skip_next = False
    for line in tb_lines:
        if "datamate/harness/kernel.py" in line.replace("\\", "/") or "datamate\\harness\\kernel.py" in line:
            skip_next = True
            continue
        if skip_next and line.startswith("    "):
            skip_next = False
            continue
        skip_next = False
        filtered.append(line)
    return "".join(filtered).strip() or f"{type(exc).__name__}: {exc}"


def _run_worker(args: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd

    from . import dates as dates_mod

    # Duplicate stdio pipes and redirect fd 0/1 to devnull so subprocesses in user cells cannot corrupt RPC
    orig_stdin_fd = os.dup(0)
    orig_stdout_fd = os.dup(1)
    try:
        devnull_fd = os.open(os.devnull, os.O_RDWR)
        try:
            os.dup2(devnull_fd, 0)
            os.dup2(devnull_fd, 1)
        finally:
            os.close(devnull_fd)
    except OSError:
        pass

    rpc_in = os.fdopen(orig_stdin_fd, "r", encoding="utf-8", errors="replace")
    rpc_out = os.fdopen(orig_stdout_fd, "w", encoding="utf-8", buffering=1)

    if args.hard_stop_sec > 0:
        t = threading.Timer(float(args.hard_stop_sec), lambda: os._exit(3))
        t.daemon = True
        t.start()

    # Apply POSIX RLIMIT_AS only for pandas (DuckDB allocator can crash under RLIMIT_AS)
    if args.engine == "pandas" and args.max_memory_mb > 0:
        try:
            import resource

            limit_bytes = int(args.max_memory_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
        except Exception:
            pass

    frozen_today = _freeze_clock(args.as_of_date)
    lunar = dates_mod.LunarCalendar(args.calendar_path) if args.calendar_path else None

    parquet_dir = Path(args.parquet_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    parquet_files = sorted(parquet_dir.glob("*.parquet"))
    pq_by_name = {pq.name: pq for pq in parquet_files}
    pq_by_stem = {pq.stem: pq for pq in parquet_files}

    # Resolve relative or PARQUET_DIR-prefixed paths safely inside parquet_dir if exact path missing
    _orig_read_parquet = pd.read_parquet

    def _safe_read_parquet(path: Any, *rp_args: Any, **rp_kwargs: Any) -> pd.DataFrame:
        if isinstance(path, (str, Path)):
            raw_p = str(path).strip()
            p_obj = Path(raw_p)
            if not p_obj.exists():
                cleaned = raw_p.replace("\\", "/")
                if cleaned.startswith("PARQUET_DIR/"):
                    cand = parquet_dir / cleaned[len("PARQUET_DIR/") :]
                    if cand.is_file():
                        path = cand
                elif p_obj.name in pq_by_name:
                    path = pq_by_name[p_obj.name]
                elif p_obj.stem in pq_by_stem and not p_obj.suffix:
                    path = pq_by_stem[p_obj.stem]
        return _orig_read_parquet(path, *rp_args, **rp_kwargs)

    pd.read_parquet = _safe_read_parquet  # type: ignore[assignment]

    def _read_table(name: str) -> pd.DataFrame:
        key = str(name).strip()
        if key.endswith(".parquet"):
            key = key[: -len(".parquet")]
        if key in pq_by_stem:
            return _orig_read_parquet(pq_by_stem[key])
        raise KeyError(f"Bảng {name!r} không tồn tại. Các bảng có sẵn: {sorted(pq_by_stem)}")

    ns: Dict[str, Any] = {
        "__name__": "__main__",
        "pd": pd,
        "np": np,
        "json": json,
        "math": math,
        "re": re,
        "Decimal": Decimal,
        "ROUND_HALF_UP": ROUND_HALF_UP,
        "datetime": dt,
        "dt": dt,
        "Path": Path,
        "today": frozen_today,
        "AS_OF_DATE": args.as_of_date,
        "PARQUET_DIR": parquet_dir,
        "WORK_DIR": work_dir,
        "ENGINE": args.engine,
        "dates": dates_mod,
        "lunar": lunar,
        "round_half_up": round_half_up,
        "round_half_up_int": round_half_up_int,
        "normalize_vi_text": normalize_vi_text,
        "normalize_for_match": normalize_for_match,
        "parse_vn_number": parse_vn_number,
        "parse_vn_date": parse_vn_date,
        "parse_vn_datetime": parse_vn_datetime,
        "parse_qty_and_unit": parse_qty_and_unit,
        "read_table": _read_table,
    }

    duck_con = None
    default_tables: Optional[Dict[str, pd.DataFrame]] = None
    default_q: Optional[Any] = None
    view_names: List[str] = []
    known_duck_columns: List[str] = []
    if args.engine == "pandas":
        tables: Dict[str, pd.DataFrame] = {}
        used_vars = set(ns.keys())
        for pq in parquet_files:
            df = _orig_read_parquet(pq)
            tables[pq.stem] = df
            var_name = _safe_identifier(pq.stem, used_vars)
            ns[var_name] = df
        ns["tables"] = tables
        default_tables = tables
    else:
        import duckdb

        duck_tmp = work_dir / "duckdb_tmp"
        duck_tmp.mkdir(parents=True, exist_ok=True)
        duck_con = duckdb.connect(":memory:")
        duck_con.execute(f"SET memory_limit='{int(args.duckdb_mem_gb)}GB'")
        duck_con.execute("SET threads=2")
        duck_con.execute(f"SET temp_directory='{duck_tmp.as_posix()}'")
        col_set: set[str] = set()
        for pq in parquet_files:
            vname = pq.stem.replace('"', "")
            duck_con.execute(f'CREATE VIEW "{vname}" AS SELECT * FROM read_parquet(\'{pq.as_posix()}\')')
            view_names.append(vname)
            try:
                desc_rows = duck_con.execute(f'DESCRIBE "{vname}"').fetchall()
                for row in desc_rows:
                    if row and row[0]:
                        col_set.add(str(row[0]))
            except Exception:
                pass
        known_duck_columns = sorted(col_set)

        def _duck_query(sql: str, params: Any = None) -> pd.DataFrame:
            rewritten = _rewrite_duckdb_sql(sql, known_duck_columns, view_names)
            try:
                if params is not None:
                    return duck_con.execute(rewritten, params).df()
                return duck_con.execute(rewritten).df()
            except Exception as exc:
                if rewritten != sql:
                    try:
                        if params is not None:
                            return duck_con.execute(sql, params).df()
                        return duck_con.execute(sql).df()
                    except Exception:
                        pass
                err_name = type(exc).__name__
                hints: List[str] = []
                if "Conversion" in err_name and "__raw" in sql:
                    hints.append(
                        'Gợi ý: Cột ngày chính đã là ISO YYYY-MM-DD — hãy lọc trực tiếp hoặc CAST("Ngày" AS DATE), KHÔNG cast cột *__raw!'
                    )
                elif "Catalog" in err_name:
                    hints.append(
                        f"Gợi ý: Các VIEW đã đăng ký sẵn trong q()/con là {view_names}. KHÔNG tạo duckdb.connect() mới."
                    )
                elif "Parser" in err_name or "Binder" in err_name:
                    hints.append(
                        'Gợi ý: Đặt tên cột tiếng Việt/có khoảng trắng trong dấu ngoặc kép "..." và kiểm tra tên cột chuẩn bằng q(\'DESCRIBE "<ten_bang>"\').'
                    )
                if hints:
                    raise type(exc)(f"{exc}\n[Kernel Hint] {' '.join(hints)}") from None
                raise

        default_q = _duck_query
        ns["con"] = duck_con
        ns["table_names"] = view_names
        ns["q"] = _duck_query

    def _emit(obj: Dict[str, Any]) -> None:
        rpc_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        rpc_out.flush()

    _emit({"ready": True, "engine": args.engine, "tables": [p.stem for p in parquet_files]})

    has_sigalrm = hasattr(signal, "SIGALRM")

    for raw_line in rpc_in:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        op = req.get("op")
        if op == "shutdown":
            if duck_con is not None:
                duck_con.close()
            break
        if op != "exec":
            _emit({"ok": False, "output": "", "error": f"Unknown op: {op}"})
            continue

        code = str(req.get("code", ""))
        call_timeout = int(req.get("timeout_sec", args.timeout_sec))
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        timed_out = False
        ok = True
        err_msg = ""

        def _alarm_handler(signum: int, frame: Any) -> None:
            raise TimeoutError(f"TimeoutExpired after {call_timeout}s")

        old_handler = None
        if has_sigalrm and call_timeout > 0:
            old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(call_timeout)

        try:
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                tree = ast.parse(code, filename="<cell>", mode="exec")
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last_expr = ast.Expression(body=tree.body.pop().value)
                    ast.fix_missing_locations(tree)
                    ast.fix_missing_locations(last_expr)
                    if tree.body:
                        exec(compile(tree, "<cell>", "exec"), ns)
                    val = eval(compile(last_expr, "<cell>", "eval"), ns)
                    if val is not None:
                        print(repr(val))
                else:
                    exec(compile(tree, "<cell>", "exec"), ns)
        except TimeoutError as te:
            ok = False
            timed_out = True
            err_msg = str(te)
        except SystemExit as se:
            if se.code not in (None, 0):
                ok = False
                err_msg = f"SystemExit({se.code})"
        except BaseException as exc:
            ok = False
            err_msg = _format_cell_traceback(exc)
            recovery_hints: List[str] = []
            if args.engine == "duckdb":
                if default_q is not None and not callable(ns.get("q")):
                    ns["q"] = default_q
                    recovery_hints.append(
                        "Bạn vừa gán đè biến `q` (VD `q = q(...)`). Kernel đã khôi phục lại hàm `q(sql)` — hãy đặt tên biến khác (VD `df = q(...)`)."
                    )
                if duck_con is not None and ns.get("con") is not duck_con:
                    ns["con"] = duck_con
                    recovery_hints.append(
                        f"Bạn vừa ghi đè kết nối `con` (VD `duckdb.connect()`). Kernel đã khôi phục kết nối `con` có sẵn các VIEW: {view_names}."
                    )
                if isinstance(exc, AttributeError) and "fetchdf" in str(exc):
                    recovery_hints.append(
                        "Hàm `q(sql)` đã trả về trực tiếp `pd.DataFrame` — KHÔNG gọi `.fetchdf()` sau `q(...)`."
                    )
            elif args.engine == "pandas":
                if default_tables is not None and not isinstance(ns.get("tables"), dict):
                    ns["tables"] = default_tables
                    recovery_hints.append(
                        "Dict `tables` có sẵn vừa bị ghi đè (VD do `import tables`). Kernel đã khôi phục `tables`."
                    )
            if recovery_hints:
                err_msg = f"{err_msg}\n[Kernel Hint] {' '.join(recovery_hints)}"
        finally:
            if has_sigalrm and call_timeout > 0:
                signal.alarm(0)
                if old_handler is not None:
                    signal.signal(signal.SIGALRM, old_handler)

        combined_out = out_buf.getvalue()
        stderr_extra = err_buf.getvalue()
        if stderr_extra:
            combined_out = f"{combined_out}\n[stderr]\n{stderr_extra}".strip()

        _emit(
            {
                "ok": ok,
                "output": _clip_output(combined_out, args.max_output_chars),
                "error": _clip_output(err_msg, args.max_output_chars),
                "timed_out": timed_out,
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--parquet-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--as-of-date", required=True)
    parser.add_argument("--engine", default="pandas", choices=["pandas", "duckdb"])
    parser.add_argument("--calendar-path", default=None)
    parser.add_argument("--timeout-sec", type=int, default=90)
    parser.add_argument("--hard-stop-sec", type=int, default=600)
    parser.add_argument("--max-memory-mb", type=int, default=6144)
    parser.add_argument("--duckdb-mem-gb", type=int, default=4)
    parser.add_argument("--max-output-chars", type=int, default=DEFAULT_MAX_OUTPUT_CHARS)
    args = parser.parse_args()
    if args.worker:
        _run_worker(args)


if __name__ == "__main__":
    main()
