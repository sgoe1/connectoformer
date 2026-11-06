#!/usr/bin/env python3
"""Clean up heavy C. elegans high-resolution ingest artifacts.

Intended workflow:
  1. Run high-res hybrid ingest to produce SWCs:
       - chunks_segmentation/
       - swc/
       - neuron_names.csv
       - connections.csv
       - coordinates.csv
  2. Verify the outputs look sane.
  3. Delete the heavy chunk cache once the SWCs are safely stored.

Usage:
  python scripts/cleanup_celegans_highres.py --data-dir data/celegans_em_highres
  python scripts/cleanup_celegans_highres.py --data-dir data/celegans_em_highres --delete
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


REQUIRED_FILES = (
    "connections.csv",
    "neuron_names.csv",
    "coordinates.csv",
)


def count_csv_rows(path: Path) -> int:
    with path.open("r") as f:
        return max(sum(1 for _ in f) - 1, 0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify and optionally delete heavy C. elegans high-res chunk caches."
    )
    parser.add_argument(
        "--data-dir",
        default="data/celegans_em_highres",
        help="Hybrid high-resolution C. elegans output directory",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete heavy chunk directories after verification",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    swc_dir = data_dir / "swc"
    chunk_dir = data_dir / "chunks_segmentation"

    print("==========================================")
    print("C. elegans High-Res Cleanup")
    print("==========================================")
    print(f"Data dir: {data_dir}")

    missing = []
    for rel in REQUIRED_FILES:
        path = data_dir / rel
        if not path.exists():
            missing.append(rel)
    if not swc_dir.exists():
        missing.append("swc/")

    if missing:
        print("")
        print("Missing required outputs:")
        for item in missing:
            print(f"  - {item}")
        raise SystemExit(1)

    swc_files = sorted(swc_dir.glob("*.swc"))
    numeric_swc = [p for p in swc_files if p.stem.isdigit()]

    print("")
    print("Verification")
    print(f"  SWC files:          {len(swc_files)}")
    print(f"  Numeric SWC names:  {len(numeric_swc)}")
    for rel in REQUIRED_FILES:
        path = data_dir / rel
        print(f"  {rel}: {count_csv_rows(path):,} rows")

    if len(swc_files) == 0:
        raise SystemExit("No SWC files found; refusing cleanup.")

    if numeric_swc:
        print("")
        print("WARNING: Some SWCs still use numeric segmentation IDs.")
        print("Cleanup is allowed, but this usually means relabeling did not complete.")

    if not chunk_dir.exists():
        print("")
        print("No chunks_segmentation/ directory found. Nothing to delete.")
        return

    total_size_bytes = sum(
        p.stat().st_size for p in chunk_dir.rglob("*") if p.is_file()
    )
    total_size_gib = total_size_bytes / (1024 ** 3)
    print(f"  chunks_segmentation size: {total_size_gib:.2f} GiB")

    if not args.delete:
        print("")
        print("Dry run only. Re-run with --delete to remove chunks_segmentation/.")
        return

    print("")
    print(f"Deleting {chunk_dir} ...")
    shutil.rmtree(chunk_dir)
    print("Done.")


if __name__ == "__main__":
    main()
