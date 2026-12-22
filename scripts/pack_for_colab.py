"""Package clean data (excluding mojibake duplicates & raw zips) and code for Google Colab Drive."""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path
from typing import List, Set

from datamate.config import load_config, resolve_data_root
from datamate.core.hygiene import find_mojibake_duplicates

CODE_INCLUDE = [
    "pyproject.toml",
    "requirements-vllm.txt",
    "requirements-unsloth.txt",
    "requirements-local.txt",
    "requirements-colab.txt",
    "configs",
    "src",
    "scripts",
    "notebooks",
    "app",
    "demo_data",
]


def collect_clean_data_files(data_root: Path) -> List[Path]:
    """Collect all competition data files excluding mojibake MD5 duplicates and original zips."""
    dups = find_mojibake_duplicates(data_root)
    skip_rel: Set[Path] = set()
    for d in dups:
        if d["is_exact_duplicate"] == "true":
            skip_rel.add(Path(d["split"]) / "data" / d["business_id"] / d["mojibake_file"])

    collected: List[Path] = []
    for p in sorted(data_root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() == ".zip":
            continue
        rel = p.relative_to(data_root)
        if rel in skip_rel:
            continue
        collected.append(p)
    return collected


def collect_code_files(repo_root: Path) -> List[Path]:
    files: List[Path] = []
    for item in CODE_INCLUDE:
        target = repo_root / item
        if target.is_file():
            files.append(target)
        elif target.is_dir():
            for p in sorted(target.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}:
                    files.append(p)
    return files


def collect_parquet_bundle_files(data_root: Path, repo_root: Path) -> List[tuple[Path, str]]:
    """Collect preprocessed Parquets + catalogs + splits + split metadata (no raw Excel/CSV)."""
    pairs: List[tuple[Path, str]] = []
    pq_root = repo_root / "artifacts" / "parquet"
    for sp in ("train", "public_test"):
        sp_pq = pq_root / sp
        if sp_pq.is_dir():
            for f in sorted(sp_pq.rglob("*")):
                if f.is_file():
                    pairs.append((f, str(Path("artifacts") / "parquet" / sp / f.relative_to(sp_pq))))

        sp_data = data_root / sp
        for meta_name in ("rulebook.md", "calendar.csv", "questions.jsonl", "answers.jsonl"):
            mf = sp_data / meta_name
            if mf.is_file():
                pairs.append((mf, str(Path("data") / sp / meta_name)))

    splits_dir = repo_root / "artifacts" / "splits"
    if splits_dir.is_dir():
        for f in sorted(splits_dir.rglob("*")):
            if f.is_file():
                pairs.append((f, str(Path("artifacts") / "splits" / f.relative_to(splits_dir))))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack clean data and code bundles for Google Colab Pro.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/colab_bundle"))
    parser.add_argument("--code-only", action="store_true", help="Only build datamate_code.tar.gz.")
    parser.add_argument(
        "--with-parquet",
        action="store_true",
        help="Build datamate_parquet_data.tar.gz (preprocessed Parquets + catalogs + metadata) instead of raw data.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    repo_root = Path(".").resolve()
    code_files = collect_code_files(repo_root)
    code_bytes = sum(f.stat().st_size for f in code_files)
    print(f"Code files:       {len(code_files)} ({code_bytes / 1e3:.1f} KB uncompressed)")

    data_root = (args.data_root or resolve_data_root(cfg, repo_root)).resolve()
    data_files: List[Path] = []
    pq_pairs: List[tuple[Path, str]] = []
    if not args.code_only:
        if args.with_parquet:
            pq_pairs = collect_parquet_bundle_files(data_root, repo_root)
            pq_bytes = sum(f.stat().st_size for f, _ in pq_pairs)
            print(f"Parquet bundle:   {len(pq_pairs)} files ({pq_bytes / 1e6:.2f} MB uncompressed)")
        else:
            data_files = collect_clean_data_files(data_root)
            data_bytes = sum(f.stat().st_size for f in data_files)
            print(f"Clean data files: {len(data_files)} ({data_bytes / 1e6:.2f} MB uncompressed)")

    if args.dry_run:
        print("[dry-run] No archives written.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    code_tar = args.out_dir / "datamate_code.tar.gz"
    with tarfile.open(code_tar, "w:gz") as tf:
        for f in code_files:
            tf.add(f, arcname=str(f.relative_to(repo_root)))
    print(f"Written: {code_tar} ({code_tar.stat().st_size / 1e3:.1f} KB)")

    if not args.code_only:
        if args.with_parquet:
            pq_tar = args.out_dir / "datamate_parquet_data.tar.gz"
            with tarfile.open(pq_tar, "w:gz") as tf:
                for f, arc in pq_pairs:
                    tf.add(f, arcname=arc)
            print(f"Written: {pq_tar} ({pq_tar.stat().st_size / 1e6:.2f} MB)")
        else:
            data_tar = args.out_dir / "datamate_clean_data.tar.gz"
            with tarfile.open(data_tar, "w:gz") as tf:
                for f in data_files:
                    tf.add(f, arcname=str(Path("data") / f.relative_to(data_root)))
            print(f"Written: {data_tar} ({data_tar.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
