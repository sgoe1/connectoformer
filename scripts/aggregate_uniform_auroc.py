"""Aggregate per-checkpoint Uniform-AUROC JSONs into a Table 2-ready CSV.

Input: a directory of JSON files written by eval/eval_uniform_auroc.py.
Each file already has 5-trial mean ± SE; this script groups by
(method-label, split) and aggregates the *per-checkpoint* means across
seeds → 5-seed mean ± SE for each cell of Table 2.

Output: CSV with one row per (method-label, split):
    label, split, n_seeds, auroc_mean, auroc_se, ap_mean, ap_se

The split label is read from the manifest TSV — pass the same TSV used
to build the array job.

Usage:
    python scripts/aggregate_uniform_auroc.py \\
        --manifest scripts/uniform_auroc_manifest.tsv \\
        --output results/uniform_auroc/table2_uniform_column.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True,
                        help="Same TSV used by run_uniform_auroc.slurm.")
    parser.add_argument("--output", required=True,
                        help="Path to write the aggregated CSV.")
    parser.add_argument("--missing-as-warning",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Skip missing JSONs with a warning (default). "
                             "Disable to fail loudly.")
    args = parser.parse_args()

    # Group JSON paths by (label, split).
    bucket = defaultdict(list)
    with open(args.manifest) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            label, split, _, out_json = parts[:4]
            bucket[(label, split)].append(out_json)

    rows = []
    for (label, split), jsons in sorted(bucket.items()):
        aurocs, aps = [], []
        for jp in jsons:
            if not os.path.exists(jp):
                msg = f"  missing JSON: {jp}"
                if args.missing_as_warning:
                    print(msg, file=sys.stderr)
                    continue
                else:
                    sys.exit(msg)
            with open(jp) as f:
                d = json.load(f)
            aurocs.append(float(d["auroc_mean"]))
            aps.append(float(d["ap_mean"]))
        if not aurocs:
            print(f"  WARN: no JSONs found for ({label}, {split})",
                  file=sys.stderr)
            continue

        # Per-checkpoint means already incorporate the within-checkpoint
        # 5-trial SE; here we compute the across-seed SE which is what
        # Table 2 reports.
        import statistics
        n = len(aurocs)
        au_m = statistics.mean(aurocs)
        ap_m = statistics.mean(aps)
        au_se = (statistics.stdev(aurocs) / (n ** 0.5)) if n > 1 else 0.0
        ap_se = (statistics.stdev(aps) / (n ** 0.5)) if n > 1 else 0.0
        rows.append({
            "label": label, "split": split, "n_seeds": n,
            "auroc_mean": round(au_m, 4),
            "auroc_se":   round(au_se, 4),
            "ap_mean":    round(ap_m, 4),
            "ap_se":      round(ap_se, 4),
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".",
                exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["label", "split", "n_seeds",
                           "auroc_mean", "auroc_se",
                           "ap_mean", "ap_se"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote {len(rows)} rows to {args.output}")
    print()
    print(f"{'label':<32s} {'split':<8s} {'n':>3s}  {'AUROC':>14s}  {'AP':>14s}")
    for row in rows:
        au_str = f"{row['auroc_mean']:.3f}±{row['auroc_se']:.3f}"
        ap_str = f"{row['ap_mean']:.3f}±{row['ap_se']:.3f}"
        print(f"{row['label']:<32s} {row['split']:<8s} {row['n_seeds']:>3d}  "
              f"{au_str:>14s}  {ap_str:>14s}")


if __name__ == "__main__":
    main()
