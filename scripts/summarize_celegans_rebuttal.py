"""Aggregate the locked C. elegans rebuttal panel at the split-seed level."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


METHODS = ("encoder_probe", "raw_probe", "random_init_probe")
COMPARISONS = (
    ("encoder_minus_raw", "encoder_probe", "raw_probe"),
    ("encoder_minus_random_init", "encoder_probe", "random_init_probe"),
)


def mean_summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    n = len(array)
    mean = float(array.mean())
    se = float(array.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    if n > 1:
        radius = float(stats.t.ppf(0.975, df=n - 1) * se)
        p_value = float(stats.ttest_1samp(array, popmean=0.0).pvalue)
    else:
        radius = 0.0
        p_value = float("nan")
    return {
        "n_split_seeds": n,
        "mean": mean,
        "se": se,
        "ci95_low": mean - radius,
        "ci95_high": mean + radius,
        "p_value": p_value,
        "values": array.tolist(),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    finite = [(name, value) for name, value in p_values.items()
              if np.isfinite(value)]
    ordered = sorted(finite, key=lambda item: item[1])
    adjusted = {}
    running = 0.0
    m = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        candidate = min(1.0, (m - rank) * value)
        running = max(running, candidate)
        adjusted[name] = running
    return adjusted


def load_runs(output_root: Path) -> list[dict]:
    runs = []
    for manifest_path in sorted(output_root.glob("*/arm_manifest.json")):
        run_dir = manifest_path.parent
        summary_path = run_dir / "celegans_summary.json"
        if not summary_path.exists():
            continue
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        with open(summary_path) as handle:
            summary = json.load(handle)
        runs.append({
            "name": run_dir.name,
            "arm": manifest["arm"],
            "summary": summary,
        })
    return runs


def aggregate_group(runs: list[dict]) -> dict:
    seeds = [int(run["arm"]["split_seed"]) for run in runs]
    result = {"split_seeds": seeds, "methods": {}, "comparisons": {}}
    for method in METHODS:
        values = [
            float(run["summary"][method]["test_auroc"])
            for run in runs
        ]
        result["methods"][method] = mean_summary(values)

    raw_p_values = {}
    for name, left, right in COMPARISONS:
        deltas = [
            float(run["summary"][left]["test_auroc"])
            - float(run["summary"][right]["test_auroc"])
            for run in runs
        ]
        result["comparisons"][name] = mean_summary(deltas)
        raw_p_values[name] = result["comparisons"][name]["p_value"]
    adjusted = holm_adjust(raw_p_values)
    for name, value in adjusted.items():
        result["comparisons"][name]["holm_p_value"] = value

    first = runs[0]["summary"]
    result["zero_shot"] = {
        method: first.get(method, {})
        for method in ("scorer", "hybrid_scorer", "cosine", "baselines")
    }
    result["hard_neg_sensitivity"] = first.get("hard_neg_sensitivity", {})

    curves = {}
    for method in METHODS:
        curve_key = method.replace("_probe", "_probe_curve")
        by_fraction = defaultdict(list)
        for run in runs:
            for row in run["summary"].get(curve_key, []):
                by_fraction[str(row["train_pair_frac"])].append(
                    float(row["test_auroc"]))
        curves[method] = {
            fraction: mean_summary(values)
            for fraction, values in sorted(
                by_fraction.items(), key=lambda item: float(item[0]))
        }
    result["transfer_curves"] = curves
    return result


def render_markdown(aggregates: dict) -> str:
    lines = ["# C. elegans Rebuttal Panel", ""]
    for group_name, group in aggregates.items():
        lines.extend([f"## {group_name}", ""])
        if "methods" not in group:
            lines.append("Diagnostic cell; not included in repeated-CV inference.")
            lines.append("")
            continue
        lines.append("| Method | AUROC mean | 95% CI | Split seeds |")
        lines.append("| --- | ---: | ---: | ---: |")
        for method, row in group["methods"].items():
            lines.append(
                f"| {method} | {row['mean']:.4f} | "
                f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | "
                f"{row['n_split_seeds']} |"
            )
        lines.extend(["", "| Paired comparison | Mean delta | 95% CI | Holm p |",
                      "| --- | ---: | ---: | ---: |"])
        for name, row in group["comparisons"].items():
            holm = row.get("holm_p_value", float("nan"))
            lines.append(
                f"| {name} | {row['mean']:+.4f} | "
                f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] | "
                f"{holm:.4g} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default="results/neurips_rebuttal_celegans_v1",
    )
    args = parser.parse_args()
    output_root = Path(args.output_root).expanduser().resolve()
    runs = load_runs(output_root)
    grouped = defaultdict(list)
    diagnostics = {}
    for run in runs:
        arm = run["arm"]
        key = f"{arm['label']}__{arm['eval_mode']}"
        if arm["eval_mode"] == "faithful":
            grouped[key].append(run)
        else:
            diagnostics[key] = {
                "split_seed": arm["split_seed"],
                "summary": run["summary"],
            }

    aggregates = {}
    for key, group_runs in sorted(grouped.items()):
        group_runs.sort(key=lambda run: int(run["arm"]["split_seed"]))
        aggregates[key] = aggregate_group(group_runs)
    aggregates.update(diagnostics)

    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "aggregate_summary.json", "w") as handle:
        json.dump(aggregates, handle, indent=2)
    markdown = render_markdown(aggregates)
    with open(output_root / "aggregate_summary.md", "w") as handle:
        handle.write(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
