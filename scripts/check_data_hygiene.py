"""Check dataset hygiene: counts, mojibake MD5 duplicates, rulebook diff, and PII warnings."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Dict, List

from datamate.config import load_config, resolve_data_root
from datamate.core.hygiene import find_mojibake_duplicates, get_split_paths, list_business_files

PII_KEYWORDS = ("cccd", "sodienthoai", "sdt", "email", "ngay_sinh", "diachi")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hygiene(data_root: Path) -> Dict[str, object]:
    report: Dict[str, object] = {"data_root": str(data_root), "splits": {}}

    cal_hashes = {}
    rb_hashes = {}

    for split in ("train", "public_test"):
        sp = get_split_paths(data_root, split)
        if not sp["split_dir"].exists():
            continue
        qs = [json.loads(l) for l in sp["questions"].read_text(encoding="utf-8").splitlines() if l.strip()]
        biz_dirs = sorted([d for d in sp["data_dir"].iterdir() if d.is_dir()], key=lambda d: d.name)

        clean_count = 0
        raw_count = 0
        ext_counts: Counter[str] = Counter()
        pii_findings: List[str] = []

        for bdir in biz_dirs:
            raw_files = [f for f in bdir.iterdir() if f.is_file() and f.name != "README.md"]
            clean_files = list_business_files(bdir, include_readme=False)
            raw_count += len(raw_files)
            clean_count += len(clean_files)
            for cf in clean_files:
                ext_counts[cf.suffix.lower()] += 1
                if cf.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
                    con = sqlite3.connect(f"file:{cf}?mode=ro", uri=True)
                    try:
                        for (tbl,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
                            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
                            hits = [c for c in cols if any(k in c.lower() for k in PII_KEYWORDS)]
                            if hits:
                                pii_findings.append(f"{split}/{bdir.name}/{cf.name}:{tbl} -> {hits}")
                    finally:
                        con.close()

        rb_hashes[split] = _file_sha256(sp["rulebook"])[:12]
        cal_hashes[split] = _file_sha256(sp["calendar"])[:12]

        split_info: Dict[str, object] = {
            "businesses": len(biz_dirs),
            "questions": len(qs),
            "raw_data_files": raw_count,
            "clean_data_files": clean_count,
            "clean_extensions": dict(ext_counts),
            "rulebook_sha256_12": rb_hashes[split],
            "rulebook_chars": len(sp["rulebook"].read_text(encoding="utf-8")),
            "calendar_sha256_12": cal_hashes[split],
            "pii_sqlite_tables": pii_findings,
        }
        if "answers" in sp:
            ans = [json.loads(l) for l in sp["answers"].read_text(encoding="utf-8").splitlines() if l.strip()]
            split_info["answer_types"] = dict(Counter(a["type"] for a in ans))
        report["splits"][split] = split_info

    moji = find_mojibake_duplicates(data_root)
    report["mojibake_duplicates"] = moji
    report["calendar_identical"] = len(set(cal_hashes.values())) == 1
    report["rulebook_differs_between_splits"] = len(set(rb_hashes.values())) > 1
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect DataMate dataset hygiene and compliance checks.")
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config()
    data_root = args.data_root or resolve_data_root(cfg)
    rep = check_hygiene(data_root)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
