"""Data hygiene: mojibake dedup, PII column detection, and Competition Data guard.

Competition Data (Zalo AI Challenge 2026, Regulation §4.1/§4.3) must never be sent to a
third-party service. `assert_safe_for_external_api` enforces that for any external LLM API.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional

MOJIBAKE_MARKERS = ("Ă", "áº", "á»", "Ã")

COMPETITION_SPLITS = ("train", "public_test", "private_test")

# Substrings (after accent/punctuation normalisation) that always indicate personal data.
PII_COL_KEYWORDS = (
    "cccd",
    "cmnd",
    "sodienthoai",
    "dienthoai",
    "sodt",
    "sdt",
    "phone",
    "email",
    "diachi",
    "address",
    "ngaysinh",
    "dob",
    "hoten",
    "tenkh",
    "tenkhach",
    "khachhangten",
    "tenbe",
    "didong",
    "sinhnhat",
    "bienso",
    "imei",
    "masothue",
    "mst",
    "stk",
    "sotaikhoan",
    "taikhoan",
    "nguoitao",
    "nguoigiao",
    "nguoiban",
    "nguoicho",
    "nhanvienban",
)

# Whole-name matches (person / customer name columns) that are PII-like or high-cardinality names.
PII_COL_EXACT = frozenset(
    {
        "ten",
        "tengoi",
        "name",
        "khach",
        "khachhang",
        "doitac",
        "customer",
        "kh",
        "nguoimua",
        "tho",
        "nhanvien",
    }
)


def normalize_col_name(name: object) -> str:
    """Lowercase, strip Vietnamese diacritics and non-alphanumerics: 'Số điện thoại' -> 'sodienthoai'."""
    s = unicodedata.normalize("NFD", str(name or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "d").lower()
    return re.sub(r"[^a-z0-9]", "", s)


def is_pii_column_name(col_name: object) -> bool:
    """Return True when a column name looks like personal data (phone, email, address, names...)."""
    norm = normalize_col_name(col_name)
    if not norm:
        return False
    if norm in PII_COL_EXACT:
        return True
    return any(k in norm for k in PII_COL_KEYWORDS)


def is_mojibake_name(name: str) -> bool:
    """Return True when a filename exhibits CP437/Latin1-decoded UTF-8 mojibake."""
    return any(marker in name for marker in MOJIBAKE_MARKERS)


def file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute MD5 hex digest for a file without loading it all into RAM."""
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def list_business_files(biz_dir: Path, include_readme: bool = False) -> List[Path]:
    """List clean data files for a business, filtering out mojibake MD5 duplicates.

    When both a clean UTF-8 file and a mojibake-named copy share the exact same MD5
    digest in the same directory, only the clean UTF-8 file is returned.
    """
    biz_dir = Path(biz_dir)
    if not biz_dir.is_dir():
        raise FileNotFoundError(f"Business directory not found: {biz_dir}")

    candidates = [
        p
        for p in sorted(biz_dir.iterdir(), key=lambda x: x.name)
        if p.is_file() and (include_readme or p.name.lower() != "readme.md")
    ]

    by_hash: Dict[str, List[Path]] = {}
    for p in candidates:
        by_hash.setdefault(file_md5(p), []).append(p)

    selected: List[Path] = []
    for group in by_hash.values():
        if len(group) == 1:
            selected.append(group[0])
            continue
        clean = [p for p in group if not is_mojibake_name(p.name)]
        if clean:
            selected.append(sorted(clean, key=lambda x: x.name)[0])
        else:
            selected.append(sorted(group, key=lambda x: x.name)[0])

    return sorted(selected, key=lambda x: x.name)


def find_mojibake_duplicates(data_root: Path) -> List[Dict[str, str]]:
    """Scan all splits under data_root for mojibake files and MD5-matching clean siblings."""
    data_root = Path(data_root)
    findings: List[Dict[str, str]] = []
    for split_dir in sorted(data_root.iterdir()):
        biz_parent = split_dir / "data"
        if not split_dir.is_dir() or not biz_parent.is_dir():
            continue
        for biz_dir in sorted(biz_parent.iterdir()):
            if not biz_dir.is_dir():
                continue
            by_hash: Dict[str, List[Path]] = {}
            for f in sorted(biz_dir.iterdir()):
                if f.is_file():
                    by_hash.setdefault(file_md5(f), []).append(f)
            for digest, files in by_hash.items():
                moji = [f for f in files if is_mojibake_name(f.name)]
                clean = [f for f in files if not is_mojibake_name(f.name)]
                for m in moji:
                    findings.append(
                        {
                            "split": split_dir.name,
                            "business_id": biz_dir.name,
                            "mojibake_file": m.name,
                            "clean_sibling": clean[0].name if clean else "",
                            "md5": digest,
                            "is_exact_duplicate": "true" if clean else "false",
                        }
                    )
    return findings


def get_split_paths(data_root: Path, split: str) -> Dict[str, Path]:
    """Return canonical paths for a dataset split ('train', 'public_test', 'private_test')."""
    split_dir = Path(data_root) / split
    paths = {
        "split_dir": split_dir,
        "data_dir": split_dir / "data",
        "rulebook": split_dir / "rulebook.md",
        "calendar": split_dir / "calendar.csv",
        "questions": split_dir / "questions.jsonl",
    }
    answers = split_dir / "answers.jsonl"
    if answers.exists():
        paths["answers"] = answers
    return paths


def is_competition_data_path(path: Path, repo_root: Optional[Path] = None) -> bool:
    """True if `path` lies inside DataMate Competition Data (data/train|public_test|private_test).

    Detection is structural, so it also catches copies of a split placed elsewhere
    (e.g. `/content/work/data/train/data/biz_101`): any ancestor directory containing a
    `rulebook.md` together with `questions.jsonl` or `calendar.csv` is a competition split.
    `demo_data/` and arbitrary user upload directories are NOT competition data.
    """
    try:
        resolved = Path(path).resolve()
    except OSError:
        resolved = Path(path)

    parts = [p.lower() for p in resolved.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "data" and parts[i + 1] in COMPETITION_SPLITS:
            return True

    probe = resolved if resolved.is_dir() else resolved.parent
    for candidate in [probe, *list(probe.parents)[:4]]:
        try:
            if (candidate / "rulebook.md").exists() and (
                (candidate / "questions.jsonl").exists() or (candidate / "calendar.csv").exists()
            ):
                return True
        except OSError:
            continue

    if repo_root is not None:
        try:
            root = Path(repo_root).resolve()
            for split in COMPETITION_SPLITS:
                split_root = root / "data" / split
                if resolved == split_root or split_root in resolved.parents:
                    return True
        except OSError:
            pass
    return False


def assert_safe_for_external_api(biz_dir: Path) -> None:
    """Raise PermissionError if `biz_dir` holds Competition Data (never send it to third parties)."""
    if is_competition_data_path(biz_dir):
        raise PermissionError(
            "Dữ liệu cuộc thi Zalo AI Challenge 2026 (Competition Data / Personal Data) không được "
            "gửi tới API bên thứ ba (Thể lệ §4.1, §4.3). Hãy dùng backend tự host (Colab vLLM / Ollama local) "
            f"hoặc dữ liệu demo_data/. Đường dẫn bị chặn: {biz_dir}"
        )
