"""Profile all businesses into Compact Schema Cards (JSON + Markdown)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from datamate.config import load_config, resolve_data_root
from datamate.core.hygiene import get_split_paths
from datamate.core.schema_profiler import profile_business, save_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Compact Schema Cards for DataMate businesses.")
    parser.add_argument("--split", choices=["train", "public_test", "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/profiles"))
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on businesses per split.")
    args = parser.parse_args()

    cfg = load_config()
    data_root = args.data_root or resolve_data_root(cfg)
    max_chars = int(cfg.agent.get("max_schema_chars", 7000))
    splits = ["train", "public_test"] if args.split == "all" else [args.split]

    t0 = time.perf_counter()
    total = 0
    for split in splits:
        sp = get_split_paths(data_root, split)
        if not sp["data_dir"].exists():
            continue
        biz_dirs = sorted([d for d in sp["data_dir"].iterdir() if d.is_dir()], key=lambda d: d.name)
        if args.limit > 0:
            biz_dirs = biz_dirs[: args.limit]
        out_dir = args.out_root / split
        for bdir in biz_dirs:
            prof = profile_business(bdir)
            save_profile(prof, out_dir, max_chars=max_chars)
            total += 1
            print(f"[{split}] {bdir.name}: {len(prof['clean_files'])} clean files profiled")

    print(f"Done: {total} businesses profiled in {time.perf_counter() - t0:.2f}s -> {args.out_root}")


if __name__ == "__main__":
    main()
