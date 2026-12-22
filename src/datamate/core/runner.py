"""Hardened subprocess Python runner for DataMate Code-as-Action execution.

Hardening (plan v2):
* The child process NEVER inherits `os.environ`. Only an OS-aware whitelist is passed, so API keys / HF tokens /
  cloud credentials are invisible to model-generated code (Windows needs SYSTEMROOT & friends to start Python).
* Runs in a throw-away temp directory (cwd, TMP, HOME all point there), hard timeout, optional RLIMIT_AS on POSIX.
* Business data is only reachable through read-only helpers (`open_sqlite_ro`); real isolation for public demos is
  the `--network=none --read-only` Docker container in `app/sandbox.Dockerfile`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from ..benchmark.metrics import validate_prediction_record
from .hygiene import list_business_files

_RESULT_PREFIX = "__DATAMATE_RESULT__:"
_META_PREFIX = "__DATAMATE_META__:"

_WRAPPER_TEMPLATE = """import ast
import json
import os
import sys
from pathlib import Path

try:
    import resource
    _mem_bytes = {max_memory_mb} * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (_mem_bytes, _mem_bytes))
except Exception:
    pass

from datamate.core.vn_utils import (
    get_tet_range,
    normalize_vi_text,
    open_sqlite_ro,
    parse_qty_and_unit,
    parse_vn_date,
    parse_vn_datetime,
    parse_vn_number,
    round_half_up,
    round_half_up_int,
)

try:
    import importlib.util as _ilu
    if _ilu.find_spec("python_calamine") is not None:
        import pandas as _pd_fast
        _orig_read_excel = _pd_fast.read_excel

        def _fast_read_excel(*args, **kwargs):
            _io_arg = args[0] if args else kwargs.get("io")
            if kwargs.get("engine") is None and _io_arg is not None and not isinstance(_io_arg, _pd_fast.ExcelFile):
                try:
                    return _orig_read_excel(*args, **{{**kwargs, "engine": "calamine"}})
                except Exception:
                    pass
            return _orig_read_excel(*args, **kwargs)

        _pd_fast.read_excel = _fast_read_excel
except Exception:
    pass

BIZ_DIR = Path({biz_dir_repr})
AS_OF_DATE = {as_of_repr}
CALENDAR_PATH = {calendar_expr}
CLEAN_FILES = [BIZ_DIR / name for name in {clean_names_repr}]
CHART_DIR = Path({chart_dir_repr})

_ORIG_VARS = {{
    "BIZ_DIR": BIZ_DIR,
    "AS_OF_DATE": AS_OF_DATE,
    "CALENDAR_PATH": CALENDAR_PATH,
    "CLEAN_FILES": list(CLEAN_FILES),
    "CHART_DIR": CHART_DIR,
}}


def _guard_var(_name, _val):
    if _name in ("BIZ_DIR", "CHART_DIR"):
        if isinstance(_val, (str, os.PathLike)) and Path(_val).is_dir():
            return _val
        return _ORIG_VARS[_name]
    if _name == "CALENDAR_PATH":
        if _ORIG_VARS["CALENDAR_PATH"] is None:
            return _val
        if isinstance(_val, (str, os.PathLike)) and Path(_val).is_file():
            return _val
        return _ORIG_VARS["CALENDAR_PATH"]
    if _name == "CLEAN_FILES":
        if (
            isinstance(_val, (list, tuple))
            and len(_val) > 0
            and all(isinstance(_p, (str, os.PathLike)) and Path(_p).is_file() for _p in _val)
        ):
            return _val
        return list(_ORIG_VARS["CLEAN_FILES"])
    if _name == "AS_OF_DATE":
        if isinstance(_val, str) and _val.strip() != _ORIG_VARS["AS_OF_DATE"]:
            return _ORIG_VARS["AS_OF_DATE"]
        return _val
    return _val


class _EnvVarGuard(ast.NodeTransformer):
    def _wrap(self, name_str, value_node, ref_node):
        call = ast.Call(
            func=ast.Name(id="_guard_var", ctx=ast.Load()),
            args=[ast.Constant(value=name_str), value_node],
            keywords=[],
        )
        return ast.copy_location(call, ref_node)

    def visit_Assign(self, node):
        self.generic_visit(node)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in _ORIG_VARS:
            node.value = self._wrap(node.targets[0].id, node.value, node)
        return node

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        if node.value is not None and isinstance(node.target, ast.Name) and node.target.id in _ORIG_VARS:
            node.value = self._wrap(node.target.id, node.value, node)
        return node


ANSWER_TYPE = None
ANSWER = None
REASON = None
CHART_SPEC = None
CLARIFICATION_QUESTION = None

_USER_CODE = {user_code_repr}
try:
    try:
        _tree = ast.parse(_USER_CODE, filename="solve_task.py")
    except SyntaxError:
        _compiled = compile(_USER_CODE, "solve_task.py", "exec")
    else:
        _tree = ast.fix_missing_locations(_EnvVarGuard().visit(_tree))
        _compiled = compile(_tree, "solve_task.py", "exec")
    exec(_compiled, globals())
except SystemExit as _se:
    if _se.code not in (None, 0):
        raise


def _json_default(o):
    # numpy / pandas scalars -> native python so numbers stay JSON numbers (not strings)
    if hasattr(o, "item") and callable(o.item):
        try:
            return o.item()
        except Exception:
            pass
    if hasattr(o, "isoformat"):
        return o.isoformat()[:10]
    try:
        from decimal import Decimal
        if isinstance(o, Decimal):
            return float(o)
    except Exception:
        pass
    return str(o)


if ANSWER_TYPE == "unanswerable":
    _rec = {{"type": "unanswerable", "reason": str(REASON or "Insufficient data")}}
elif ANSWER_TYPE == "abstain":
    _rec = {{"type": "abstain"}}
else:
    _rec = {{"type": ANSWER_TYPE, "answer": ANSWER}}

_meta = {{}}
if CLARIFICATION_QUESTION:
    _meta["clarification"] = str(CLARIFICATION_QUESTION)
if CHART_SPEC is not None:
    try:
        _meta["chart_spec"] = json.loads(json.dumps(CHART_SPEC, ensure_ascii=False, default=_json_default))
    except Exception:
        pass

print("{result_prefix}" + json.dumps(_rec, ensure_ascii=False, default=_json_default))
if _meta:
    print("{meta_prefix}" + json.dumps(_meta, ensure_ascii=False, default=_json_default))
"""

_COMMON_ENV_KEYS = ("PATH",)
_WINDOWS_ENV_KEYS = ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
_POSIX_ENV_KEYS = ("LD_LIBRARY_PATH",)


@dataclass
class ExecutionResult:
    ok: bool
    record: Optional[Dict[str, Any]]
    stdout: str
    stderr: str
    error_type: str
    elapsed_sec: float
    chart_spec: Optional[Dict[str, Any]] = None
    chart_png_bytes: Optional[bytes] = None
    clarification: Optional[str] = None


def _build_sandbox_env(src_root: Path, tmp_dir: str) -> Dict[str, str]:
    """Minimal, OS-aware environment for the child process. Never copies secrets from `os.environ`."""
    env: Dict[str, str] = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "PYTHONPATH": str(src_root),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TMPDIR": tmp_dir,
        "TEMP": tmp_dir,
        "TMP": tmp_dir,
        "HOME": tmp_dir,
    }
    keys = list(_COMMON_ENV_KEYS) + (list(_WINDOWS_ENV_KEYS) if os.name == "nt" else list(_POSIX_ENV_KEYS))
    for key in keys:
        # os.environ is case-insensitive on Windows; read by upper-case name
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    return env


def _collect_charts(chart_dir: Path) -> tuple[Optional[Dict[str, Any]], Optional[bytes]]:
    chart_spec: Optional[Dict[str, Any]] = None
    png_bytes: Optional[bytes] = None
    if not chart_dir.is_dir():
        return None, None
    for p in sorted(chart_dir.glob("*.plotly.json")):
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "data" in loaded:
                chart_spec = loaded
                break
        except (OSError, json.JSONDecodeError):
            continue
    for p in sorted(chart_dir.glob("*.png")):
        try:
            png_bytes = p.read_bytes()
            break
        except OSError:
            continue
    return chart_spec, png_bytes


def run_python_code(
    code: str,
    biz_dir: Path,
    as_of_date: str,
    calendar_path: Optional[Path] = None,
    timeout_sec: int = 30,
    max_memory_mb: int = 2048,
    src_root: Optional[Path] = None,
) -> ExecutionResult:
    """Execute model-generated Python code in an isolated temp directory and validate its output."""
    t0 = time.perf_counter()
    biz_dir = Path(biz_dir).resolve()
    calendar_expr = f"Path({str(Path(calendar_path).resolve())!r})" if calendar_path else "None"

    src_root = Path(__file__).resolve().parents[2] if src_root is None else Path(src_root).resolve()
    clean_names = [p.name for p in list_business_files(biz_dir, include_readme=False)]

    with tempfile.TemporaryDirectory() as tmp_dir:
        chart_dir = Path(tmp_dir) / "charts"
        chart_dir.mkdir(parents=True, exist_ok=True)

        script_text = _WRAPPER_TEMPLATE.format(
            max_memory_mb=int(max_memory_mb),
            biz_dir_repr=repr(str(biz_dir)),
            as_of_repr=repr(str(as_of_date)),
            calendar_expr=calendar_expr,
            clean_names_repr=repr(clean_names),
            chart_dir_repr=repr(str(chart_dir)),
            user_code_repr=repr(code.rstrip()),
            result_prefix=_RESULT_PREFIX,
            meta_prefix=_META_PREFIX,
        )
        script_path = Path(tmp_dir) / "solve_task.py"
        script_path.write_text(script_text, encoding="utf-8")

        try:
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", str(script_path)],
                cwd=tmp_dir,
                env=_build_sandbox_env(src_root, tmp_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired as exc:
            raw_out = exc.stdout
            if isinstance(raw_out, bytes):
                raw_out = raw_out.decode("utf-8", errors="replace")
            return ExecutionResult(
                ok=False,
                record=None,
                stdout=(raw_out or "")[-1000:],
                stderr=f"TimeoutExpired after {timeout_sec}s",
                error_type="timeout",
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        chart_spec, chart_png = _collect_charts(chart_dir)

    elapsed = round(time.perf_counter() - t0, 3)
    if proc.returncode != 0:
        return ExecutionResult(
            ok=False,
            record=None,
            stdout=proc.stdout[-1000:],
            stderr=proc.stderr[-1500:],
            error_type="runtime_error",
            elapsed_sec=elapsed,
        )

    raw_line: Optional[str] = None
    meta_line: Optional[str] = None
    for line in reversed(proc.stdout.splitlines()):
        if raw_line is None and line.startswith(_RESULT_PREFIX):
            raw_line = line[len(_RESULT_PREFIX) :]
        elif meta_line is None and line.startswith(_META_PREFIX):
            meta_line = line[len(_META_PREFIX) :]
        if raw_line is not None and meta_line is not None:
            break

    if raw_line is None:
        return ExecutionResult(
            ok=False,
            record=None,
            stdout=proc.stdout[-1000:],
            stderr=proc.stderr[-1000:] or "Missing result output",
            error_type="missing_result",
            elapsed_sec=elapsed,
        )

    meta: Dict[str, Any] = {}
    if meta_line:
        try:
            meta = json.loads(meta_line)
        except json.JSONDecodeError:
            meta = {}
    if isinstance(meta.get("chart_spec"), dict) and "data" in meta["chart_spec"]:
        chart_spec = meta["chart_spec"]
    clarification = meta.get("clarification") if isinstance(meta.get("clarification"), str) else None

    try:
        record = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        return ExecutionResult(
            ok=False,
            record=None,
            stdout=proc.stdout[-1000:],
            stderr=f"JSONDecodeError: {exc}",
            error_type="json_error",
            elapsed_sec=elapsed,
        )

    valid, reason = validate_prediction_record(record)
    if not valid:
        return ExecutionResult(
            ok=False,
            record=record,
            stdout=proc.stdout[-1000:],
            stderr=f"Schema validation failed: {reason} (got {record})",
            error_type="format_error",
            elapsed_sec=elapsed,
            chart_spec=chart_spec,
            chart_png_bytes=chart_png,
            clarification=clarification,
        )

    return ExecutionResult(
        ok=True,
        record=record,
        stdout=proc.stdout[-1000:],
        stderr=proc.stderr[-1000:],
        error_type="ok",
        elapsed_sec=elapsed,
        chart_spec=chart_spec,
        chart_png_bytes=chart_png,
        clarification=clarification,
    )
