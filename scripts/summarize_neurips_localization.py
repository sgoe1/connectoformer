#!/usr/bin/env python3
"""Audit existing localization runs without retraining or checkpoint inference.

The script consumes JSON emitted by ``scripts/fetch_wandb_run.py --json``.
It reports the last W&B summary value for strict and soft localization metrics,
but does not silently substitute an earlier or best epoch when the final
summary is incomplete. This makes the audit conservative and keeps the
single-seed exploratory resolution arms separate from the incomplete seeded
``experimental_v2_postloc`` confirmation panel.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


METRICS = {
    "combined_auroc": "eval/syn_node/syn_node_auroc",
    "pre_auroc": "eval/syn_node/syn_node_pre_auroc",
    "post_auroc": "eval/syn_node/syn_node_post_auroc",
    "pre_p10": "eval/syn_node/syn_node_pre_p10",
    "post_p10": "eval/syn_node/syn_node_post_p10",
    "pre_r10": "eval/syn_node/syn_node_pre_r10",
    "post_r10": "eval/syn_node/syn_node_post_r10",
    "pre_soft_r10": "eval/syn_node/syn_node_pre_soft_r10",
    "post_soft_r10": "eval/syn_node/syn_node_post_soft_r10",
    "pre_label_survival": "eval/syn_node/syn_node_pre_label_survival",
    "post_label_survival": "eval/syn_node/syn_node_post_label_survival",
    "pre_lost_all_frac": "eval/syn_node/syn_node_pre_label_lost_all_frac",
    "post_lost_all_frac": "eval/syn_node/syn_node_post_label_lost_all_frac",
}

RESOLUTION_ARMS = {
    "loc_asym_post512",
    "loc_asym_post768",
    "loc_centroid_prox_post512",
    "loc_pairwise_prox_post512",
    "loc_fulltoken_syn_aux",
    "loc_hier32_post512",
}


def _load_fetch_json(path: Path) -> list[dict[str, Any]]:
    text = path.read_text()
    start = text.find("[")
    if start < 0:
        raise ValueError(f"{path} does not contain a JSON list")
    payload = json.loads(text[start:])
    if not isinstance(payload, list):
        raise ValueError(f"{path} JSON payload is not a list")
    return payload


def _finite(value: Any) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _run_priority(run: dict[str, Any]) -> tuple[int, float]:
    state = run.get("info", {}).get("state", "")
    epoch = _finite(run.get("summary", {}).get("epoch")) or -1.0
    return (1 if state == "finished" else 0, epoch)


def _deduplicate(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for run in runs:
        name = run.get("info", {}).get("name")
        if not name:
            continue
        if name not in selected or _run_priority(run) > _run_priority(selected[name]):
            selected[name] = run
    return selected


def _row(run: dict[str, Any], group: str) -> dict[str, Any]:
    info = run.get("info", {})
    config = run.get("config", {})
    summary = run.get("summary", {})
    values = {
        label: _finite(summary.get(key))
        for label, key in METRICS.items()
    }
    required = ("pre_auroc", "post_auroc", "pre_p10", "post_p10")
    return {
        "group": group,
        "name": info.get("name"),
        "run_id": info.get("id"),
        "state": info.get("state"),
        "epoch": _finite(summary.get("epoch")),
        "seed": config.get("random_seed"),
        "pre_score_k": config.get("cross_attn_pre_score_k")
        or config.get("cross_attn_score_k"),
        "post_score_k": config.get("cross_attn_post_score_k")
        or config.get("cross_attn_score_k"),
        "proximity_sampling": bool(
            config.get("cross_attn_proximity_sampling", False)
        ),
        "proximity_mode": config.get("cross_attn_proximity_mode"),
        "full_token_aux": bool(config.get("synapse_node_full_tokens", False)),
        "metrics": values,
        "final_summary_complete": all(values[key] is not None for key in required),
    }


def build_audit(inputs: list[Path]) -> dict[str, Any]:
    rows = []
    group_counts = {}
    for path in inputs:
        group = path.stem
        selected = _deduplicate(_load_fetch_json(path))
        group_counts[group] = {
            "n_runs": len(selected),
            "finished": sum(
                run.get("info", {}).get("state") == "finished"
                for run in selected.values()
            ),
            "crashed": sum(
                run.get("info", {}).get("state") == "crashed"
                for run in selected.values()
            ),
        }
        for name, run in sorted(selected.items()):
            if group == "experimental_v1" and name not in RESOLUTION_ARMS:
                continue
            rows.append(_row(run, group))

    scout = [row for row in rows if row["group"] == "experimental_v1"]
    confirm = [
        row for row in rows
        if row["group"] == "experimental_v2_postloc"
    ]
    complete_scout = [row for row in scout if row["final_summary_complete"]]
    best_by_metric = {}
    for metric in ("pre_auroc", "post_auroc", "pre_p10", "post_p10",
                   "pre_soft_r10", "post_soft_r10"):
        candidates = [
            row for row in complete_scout
            if row["metrics"].get(metric) is not None
        ]
        if candidates:
            best = max(candidates, key=lambda row: row["metrics"][metric])
            best_by_metric[metric] = {
                "name": best["name"],
                "value": best["metrics"][metric],
            }

    confirm_finished = [row for row in confirm if row["state"] == "finished"]
    conclusion = (
        "The resolution scout is exploratory and single-seed. The seeded "
        "confirmation panel is not complete, so no architecture-level "
        "localization improvement can be claimed from these runs. The fixed "
        "finished primary-checkpoint CPU evaluation is required for the "
        "rebuttal update."
    )
    return {
        "schema_version": 1,
        "inputs": [str(path) for path in inputs],
        "group_counts": group_counts,
        "rows": rows,
        "resolution_scout": {
            "expected_arms": sorted(RESOLUTION_ARMS),
            "n_present": len(scout),
            "n_complete_final_summaries": len(complete_scout),
            "best_by_metric": best_by_metric,
        },
        "seeded_confirmation": {
            "n_runs": len(confirm),
            "n_finished": len(confirm_finished),
            "complete": len(confirm) == 30 and len(confirm_finished) == 30,
        },
        "conclusion": conclusion,
    }


def _fmt(value: float | None) -> str:
    return "missing" if value is None else f"{value:.4f}"


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    lines = [
        "# NeurIPS Localization Audit",
        "",
        audit["conclusion"],
        "",
        "## Token-resolution scout",
        "",
        "| Arm | State | Epoch | pre/post K | Pre AUROC | Post AUROC | "
        "Pre P@10 | Post P@10 | Pre soft R@10 | Post soft R@10 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in audit["rows"]:
        if row["group"] != "experimental_v1":
            continue
        metrics = row["metrics"]
        lines.append(
            f"| `{row['name']}` | {row['state']} | "
            f"{_fmt(row['epoch'])} | "
            f"{row['pre_score_k']}/{row['post_score_k']} | "
            f"{_fmt(metrics['pre_auroc'])} | "
            f"{_fmt(metrics['post_auroc'])} | "
            f"{_fmt(metrics['pre_p10'])} | "
            f"{_fmt(metrics['post_p10'])} | "
            f"{_fmt(metrics['pre_soft_r10'])} | "
            f"{_fmt(metrics['post_soft_r10'])} |"
        )

    confirm = audit["seeded_confirmation"]
    lines.extend([
        "",
        "## Seeded confirmation",
        "",
        f"`experimental_v2_postloc` has {confirm['n_finished']}/"
        f"{confirm['n_runs']} finished runs. It is therefore "
        f"{'complete' if confirm['complete'] else 'incomplete'} and must not "
        "be used for a confirmatory localization claim.",
        "",
        "Missing final-summary metrics are shown as `missing`; the audit does "
        "not cherry-pick an earlier or best epoch.",
        "",
    ])
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/neurips_rebuttal_localization_audit_v1"),
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    audit = build_audit(args.inputs)
    json_path = args.output_root / "localization_audit.json"
    md_path = args.output_root / "localization_audit.md"
    json_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    write_markdown(audit, md_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
