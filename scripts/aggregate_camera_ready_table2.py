#!/usr/bin/env python3
"""Aggregate the camera-ready three-split study into the paper's tables.

Reads ``<root>/<arm>/endpoint.json`` written by
``scripts/run_camera_ready_study.py`` for all 300 arms and produces:

- Table 2 and the complete-results / learned-overlap appendix tables:
  AUROC (or AP) mean +/- SE over five replicate units per split. Random
  first averages its four folds within each partition seed; Region and Ball
  units are seeds. Rule baselines are scored on the same panels.
- The paired-effects appendix table: for each of the seven architecture
  contrasts, the mean paired difference over the same five units with a
  two-sided t-based 95% interval (df = 4, unadjusted), the two-sided paired
  t-test p-value, and the Holm-adjusted p-value across the seven contrasts,
  separately for each split and endpoint.

Outputs ``table2.md``, ``summary.json`` and ``replicates.csv`` (seed-level
values) in ``--output-dir`` (default: ``<root>/aggregate``).

Usage:
    python scripts/aggregate_camera_ready_table2.py --root results/camera_ready
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import statistics
from pathlib import Path

from scipy.stats import t as student_t

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("random", "region", "ball")
ENDPOINTS = ("overall", "hard", "in_type")
ENDPOINT_NAMES = {"overall": "Overall", "hard": "Hard", "in_type": "In-Type"}

# Row label -> recipe (or "rule:<name>" for the untrained rule baselines),
# grouped as in the paper's tables.
TABLE_BLOCKS = {
    "Rule baselines": {
        "Hemilineage": "rule:hemilineage",
        "Soma proximity": "rule:soma_proximity",
        "Arbor overlap": "rule:arbor_overlap",
    },
    "Morphology only": {
        "MLP (54-D tokens)": "mlp54",
        "MLP (25-D summary)": "mlp25",
        "MLP (79-D combined)": "mlp79",
        "Connectoformer (tokens)": "tokens",
        "Connectoformer + summary": "conditioned",
    },
    "+ fixed arbor prior": {
        "MLP (25-D summary)": "mlp25_fixed",
        "MLP (79-D combined)": "mlp79_fixed",
        "Connectoformer + summary": "conditioned_fixed",
    },
    "+ learned overlap (appendix)": {
        "MLP (79-D combined)": "mlp79_learned",
        "Connectoformer + summary": "conditioned_learned",
    },
}

# The seven paired contrasts (A - B) of the paired-effects table; Holm
# correction runs across these seven within each split and endpoint.
CONTRASTS = (
    ("Conn. + summary - 79-D MLP", "conditioned", "mlp79"),
    ("+ arbor prior: Conn. - 25-D MLP", "conditioned_fixed", "mlp25_fixed"),
    ("+ arbor prior: Conn. - 79-D MLP", "conditioned_fixed", "mlp79_fixed"),
    ("+ learned overlap: Conn. - 79-D MLP", "conditioned_learned", "mlp79_learned"),
    ("Tokens only - 54-D MLP", "tokens", "mlp54"),
    ("Tokens only - 25-D MLP", "tokens", "mlp25"),
    ("Tokens only - 79-D MLP", "tokens", "mlp79"),
)


def _load_study():
    path = REPO_ROOT / "configs" / "camera_ready_table2_sweep.py"
    spec = importlib.util.spec_from_file_location("camera_ready_table2_sweep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_runs(root: Path, sweep: list[dict], measure: str = "auroc") -> list[dict]:
    """One row per (series, split, seed, fold, endpoint) from all endpoints.

    ``series`` is a recipe name or ``rule:<name>``. Rule baselines are
    deterministic given the panel, so they must agree across recipes; the
    value from the first recipe is kept.
    """
    rows, rule_values, missing = [], {}, []
    for arm in sweep:
        path = root / arm["name"] / "endpoint.json"
        if not path.exists():
            missing.append(arm["name"])
            continue
        report = json.loads(path.read_text())
        if report["arm"]["name"] != arm["name"] or report.get("selection") != "val_auroc":
            raise ValueError(f"Endpoint does not match its arm or was not val-selected: {path}")
        key = (arm["split"], arm["seed"], arm["fold"])
        for endpoint in ENDPOINTS:
            rows.append({"series": arm["recipe"], "split": arm["split"], "seed": arm["seed"],
                         "fold": arm["fold"], "endpoint": endpoint,
                         "value": float(report["metrics"][endpoint][measure])})
            for rule, metrics in report["rules"].items():
                value = float(metrics[endpoint][measure])
                previous = rule_values.setdefault((rule, endpoint, key), value)
                if not math.isclose(previous, value, rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"Rule {rule} differs across recipes on panel {arm['panel']}")
    if missing:
        raise FileNotFoundError(f"{len(missing)} of {len(sweep)} arms have no endpoint.json, "
                                f"e.g. {missing[:3]}")
    for (rule, endpoint, (split, seed, fold)), value in rule_values.items():
        rows.append({"series": f"rule:{rule}", "split": split, "seed": seed,
                     "fold": fold, "endpoint": endpoint, "value": value})
    return rows


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def replicate_values(rows: list[dict], series: str, split: str, endpoint: str,
                     seeds) -> list[float]:
    """Five replicate units in seed order; Random averages its four folds per seed."""
    expected = set(range(4)) if split == "random" else {None}
    values = []
    for seed in seeds:
        selected = [r for r in rows if r["series"] == series and r["split"] == split
                    and r["endpoint"] == endpoint and r["seed"] == seed]
        if len(selected) != len(expected) or {r["fold"] for r in selected} != expected:
            raise ValueError(f"Incomplete or duplicate {series}/{split}/{endpoint} seed {seed}")
        if not all(math.isfinite(r["value"]) for r in selected):
            raise ValueError(f"Non-finite value for {series}/{split}/{endpoint} seed {seed}")
        values.append(statistics.mean(r["value"] for r in selected))
    return values


def mean_se(values: list[float]) -> dict:
    sd = statistics.stdev(values)
    return {"mean": statistics.mean(values), "sd": sd, "se": sd / math.sqrt(len(values)),
            "n": len(values), "replicate_values": list(values)}


def paired_effect(a: list[float], b: list[float]) -> dict:
    """Paired difference A - B with a two-sided t interval and t-test p-value."""
    if len(a) != len(b):
        raise ValueError("Paired series differ in length")
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean = statistics.mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(n)
    half = student_t.ppf(0.975, n - 1) * se
    if se > 0:
        p = float(2 * student_t.sf(abs(mean) / se, n - 1))
    else:
        p = 0.0 if mean != 0 else 1.0
    return {"mean": mean, "ci_low": mean - half, "ci_high": mean + half, "p": p,
            "n": n, "a_wins": sum(d > 0 for d in diffs), "differences": diffs}


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def summarize(rows: list[dict], seeds, alpha: float = 0.05) -> dict:
    cells = {}
    for block in TABLE_BLOCKS.values():
        for series in block.values():
            for split in SPLITS:
                for endpoint in ENDPOINTS:
                    cells[f"{series}|{split}|{endpoint}"] = mean_se(
                        replicate_values(rows, series, split, endpoint, seeds))
    effects = {}
    for split in SPLITS:
        for endpoint in ENDPOINTS:
            family = []
            for label, a, b in CONTRASTS:
                family.append(paired_effect(
                    replicate_values(rows, a, split, endpoint, seeds),
                    replicate_values(rows, b, split, endpoint, seeds)))
            for (label, a, b), effect, p_holm in zip(
                    CONTRASTS, family, holm([e["p"] for e in family])):
                effect.update(contrast=label, a=a, b=b, p_holm=p_holm,
                              holm_significant=p_holm < alpha)
                effects[f"{label}|{split}|{endpoint}"] = effect
    return {"cells": cells, "paired_effects": effects}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _fmt(x: float) -> str:
    return f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"-{-x:.3f}".replace("0.", ".", 1)


def _signed(x: float) -> str:
    return ("+" if x >= 0 else "-") + _fmt(abs(x))


def render_markdown(summary: dict, measure: str) -> str:
    header = "| Method | " + " | ".join(
        f"{split.title()} {ENDPOINT_NAMES[e]}" for split in SPLITS for e in ENDPOINTS) + " |"
    rule = "|---" * (1 + len(SPLITS) * len(ENDPOINTS)) + "|"
    lines = [f"## Table 2 and complete results ({measure.upper()}, mean ± SE over 5 units)",
             "", header, rule]
    for block, rows in TABLE_BLOCKS.items():
        lines.append(f"| *{block}* |" + " |" * (len(SPLITS) * len(ENDPOINTS)))
        for label, series in rows.items():
            values = [summary["cells"][f"{series}|{split}|{e}"] for split in SPLITS for e in ENDPOINTS]
            lines.append(f"| {label} | " + " | ".join(
                f"{_fmt(v['mean'])} ± {_fmt(v['se'])}" for v in values) + " |")
    lines += ["", f"## Paired effects ({measure.upper()} difference A − B, "
              "unadjusted t 95% CI; * = significant after Holm across the 7 contrasts "
              "within split and endpoint)", "",
              "| Contrast | Split | " + " | ".join(ENDPOINT_NAMES[e] for e in ENDPOINTS) + " |",
              "|---|---|---|---|---|"]
    for label, _, _ in CONTRASTS:
        for split in SPLITS:
            cells = []
            for e in ENDPOINTS:
                eff = summary["paired_effects"][f"{label}|{split}|{e}"]
                cells.append(f"{_signed(eff['mean'])} [{_signed(eff['ci_low'])}, "
                             f"{_signed(eff['ci_high'])}]" + ("*" if eff["holm_significant"] else ""))
            lines.append(f"| {label} | {split.title()} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_replicates(path: Path, rows: list[dict], seeds) -> None:
    series = sorted({r["series"] for r in rows})
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["series", "split", "endpoint", "seed", "value", "n_folds_averaged"])
        for name in series:
            for split in SPLITS:
                for endpoint in ENDPOINTS:
                    values = replicate_values(rows, name, split, endpoint, seeds)
                    for seed, value in zip(seeds, values):
                        writer.writerow([name, split, endpoint, seed, f"{value:.6f}",
                                         4 if split == "random" else 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, required=True,
                        help="Study root passed to run_camera_ready_study.py")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--measure", choices=("auroc", "ap"), default="auroc")
    args = parser.parse_args()

    study = _load_study()
    rows = load_runs(args.root, study.SWEEP, args.measure)
    summary = summarize(rows, study.SEEDS)
    output = args.output_dir or args.root / "aggregate"
    output.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(summary, args.measure)
    suffix = "" if args.measure == "auroc" else f"_{args.measure}"
    (output / f"table2{suffix}.md").write_text(markdown)
    (output / f"summary{suffix}.json").write_text(json.dumps(
        {"study": study.SWEEP_NAME, "measure": args.measure, **summary}, indent=2))
    write_replicates(output / f"replicates{suffix}.csv", rows, study.SEEDS)
    print(markdown)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
