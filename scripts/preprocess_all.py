"""Preprocess DataMate businesses (or demo_data) into lossless Parquets + catalog.md at 0 CU."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from datamate.config import load_config, resolve_data_root
from datamate.harness.preprocess import PreprocessReport, preprocess_business


def _iter_businesses(data_root: Path, repo_root: Path, split: str) -> List[Tuple[str, Path]]:
    targets: List[Tuple[str, Path]] = []
    if split in {"train", "public_test"}:
        biz_parent = data_root / split / "data"
        if not biz_parent.is_dir():
            raise FileNotFoundError(f"Split directory not found: {biz_parent}")
        for d in sorted(biz_parent.iterdir()):
            if d.is_dir():
                targets.append((split, d))
    elif split == "demo":
        demo_root = repo_root / "demo_data"
        if not demo_root.is_dir():
            raise FileNotFoundError(f"demo_data directory not found: {demo_root}")
        for d in sorted(demo_root.iterdir()):
            if d.is_dir():
                targets.append(("demo", d))
    elif split == "all":
        for sp in ("train", "public_test"):
            biz_parent = data_root / sp / "data"
            if biz_parent.is_dir():
                for d in sorted(biz_parent.iterdir()):
                    if d.is_dir():
                        targets.append((sp, d))
        demo_root = repo_root / "demo_data"
        if demo_root.is_dir():
            for d in sorted(demo_root.iterdir()):
                if d.is_dir():
                    targets.append(("demo", d))
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Lossless Parquet preprocessing for DataMate businesses (0 CU).")
    parser.add_argument("--split", default="train", choices=["train", "public_test", "demo", "all"])
    parser.add_argument("--biz-dir", type=Path, default=None, help="Preprocess a single business directory.")
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/parquet"))
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config()
    repo_root = Path(".").resolve()
    data_root = (args.data_root or resolve_data_root(cfg, repo_root)).resolve()

    if args.biz_dir is not None:
        biz_dir = args.biz_dir.resolve()
        out_dir = (args.out_root / biz_dir.name).resolve()
        rep = preprocess_business(biz_dir, out_dir)
        readme = biz_dir / "README.md"
        if readme.is_file():
            shutil.copy2(readme, out_dir / "README.md")
        print(
            f"[OK] {rep.business_id}: tables={len(rep.tables)}, excluded={len(rep.excluded_tables)}, warnings={len(rep.warnings)}"
        )
        return

    targets = _iter_businesses(data_root, repo_root, args.split)
    if not targets:
        print(f"No businesses found for split={args.split}", file=sys.stderr)
        raise SystemExit(1)

    failures: List[str] = []
    warn_businesses = 0
    summary_rows: List[Dict[str, object]] = []

    for sp, biz_dir in targets:
        out_dir = (args.out_root / sp / biz_dir.name).resolve()
        try:
            rep: PreprocessReport = preprocess_business(biz_dir, out_dir)
            readme = biz_dir / "README.md"
            if readme.is_file():
                shutil.copy2(readme, out_dir / "README.md")
            if not rep.catalog_path.is_file():
                failures.append(f"{sp}/{biz_dir.name}: missing catalog.md")
            if rep.warnings:
                warn_businesses += 1
            total_rows = sum(t["rows"] for t in rep.tables)
            excl_rows = sum(t["rows"] for t in rep.excluded_tables)
            summary_rows.append(
                {
                    "split": sp,
                    "business_id": rep.business_id,
                    "tables": len(rep.tables),
                    "rows": total_rows,
                    "excluded_rows": excl_rows,
                    "warnings": len(rep.warnings),
                }
            )
            print(
                f"[OK] {sp}/{rep.business_id}: {len(rep.tables)} tables, {total_rows} rows "
                f"(excluded={excl_rows}, warnings={len(rep.warnings)})",
                flush=True,
            )
        except Exception as exc:
            failures.append(f"{sp}/{biz_dir.name}: {exc}")
            print(f"[FAIL] {sp}/{biz_dir.name}: {exc}", file=sys.stderr)

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_root / f"preprocess_summary_{args.split}.json"
    summary_path.write_text(
        json.dumps(
            {
                "split": args.split,
                "total_businesses": len(targets),
                "failures": failures,
                "businesses_with_warnings": warn_businesses,
                "rows": summary_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Summary written to {summary_path} (failures={len(failures)}, warn_businesses={warn_businesses})")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
