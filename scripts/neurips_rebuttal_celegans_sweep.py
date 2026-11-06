"""Locked C. elegans rebuttal evaluation panel.

The primary cells repeat five neuron-disjoint CV partitions for the submitted
checkpoint and one prespecified post-submission checkpoint. Two single-seed
pure-token cells are diagnostics and are never pooled with the faithful cells.

Usage:
    python scripts/neurips_rebuttal_celegans_sweep.py --describe
    python scripts/neurips_rebuttal_celegans_sweep.py --index 0 --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


SPLIT_SEEDS = (42, 256, 512, 1024, 2048)
CHECKPOINTS = (
    {
        "label": "submitted_pareto_v17",
        "path": "results/6750024_pareto_v17/bidir_hybrid/best.pt",
        "role": "primary",
        "supports_morpho_summary": False,
    },
    {
        "label": "updated_pareto_v28",
        "path": (
            "results/7397288_pareto_v28/"
            "prox_hybrid_dense_k256_hier16_synsoft_sharp_rank01/best.pt"
        ),
        "role": "prespecified_secondary",
        "supports_morpho_summary": True,
    },
)


def build_arms() -> list[dict]:
    arms = []
    for checkpoint in CHECKPOINTS:
        for split_seed in SPLIT_SEEDS:
            arms.append({
                **checkpoint,
                "eval_mode": "faithful",
                "split_seed": split_seed,
                "include_random_init_control": True,
                "confirmatory": checkpoint["role"] == "primary",
            })
    for checkpoint in CHECKPOINTS:
        if not checkpoint["supports_morpho_summary"]:
            continue
        arms.append({
            **checkpoint,
            "eval_mode": "pure-token",
            "split_seed": SPLIT_SEEDS[0],
            "include_random_init_control": True,
            "confirmatory": False,
            "role": "diagnostic",
        })
    for index, arm in enumerate(arms):
        arm["index"] = index
        arm["name"] = (
            f"{arm['label']}__{arm['eval_mode']}__split{arm['split_seed']}"
        )
    return arms


ARMS = build_arms()


def git_head(repo_dir: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument(
        "--artifact-root",
        default=None,
        help="Root containing checkpoint result paths (default: repo-dir)",
    )
    parser.add_argument("--data-dir", default=os.environ.get("CONNECTOFORMER_CELEGANS_DIR", "data/celegans_witvliet"))
    parser.add_argument(
        "--output-root",
        default="results/neurips_rebuttal_celegans_v1",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--probe-epochs", type=int, default=150)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.describe:
        print(json.dumps(ARMS, indent=2))
        return
    if args.index is None:
        raise SystemExit("--index is required unless --describe is used")
    if args.index < 0 or args.index >= len(ARMS):
        raise SystemExit(f"--index must be in [0, {len(ARMS) - 1}]")

    repo_dir = Path(args.repo_dir).expanduser().resolve()
    artifact_root = (
        Path(args.artifact_root).expanduser().resolve()
        if args.artifact_root else repo_dir
    )
    arm = ARMS[args.index]
    checkpoint = artifact_root / arm["path"]
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = repo_dir / data_dir
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = repo_dir / output_root
    output_dir = output_root / arm["name"]
    summary_path = output_dir / "celegans_summary.json"

    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")
    if not data_dir.is_dir():
        raise SystemExit(f"Data directory not found: {data_dir}")
    if summary_path.exists() and not args.force:
        print(f"Already complete: {summary_path}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "panel": "neurips_rebuttal_celegans_v1",
        "arm": arm,
        "repo_dir": str(repo_dir),
        "artifact_root": str(artifact_root),
        "git_commit": git_head(repo_dir),
        "checkpoint": str(checkpoint),
        "data_dir": str(data_dir),
        "device": args.device,
        "probe_epochs": args.probe_epochs,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }
    with open(output_dir / "arm_manifest.json", "w") as handle:
        json.dump(manifest, handle, indent=2)

    command = [
        sys.executable,
        "eval/celegans/evaluate.py",
        "--checkpoint",
        str(checkpoint),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--device",
        args.device,
        "--eval-mode",
        arm["eval_mode"],
        "--probe-seed",
        str(arm["split_seed"]),
        "--probe-epochs",
        str(args.probe_epochs),
        "--n-folds",
        "5",
        "--probe-hidden-dim",
        "64",
        "--probe-proj-dim",
        "32",
        "--transfer-fracs",
        "0.05,0.1,0.25,0.5,1.0",
        "--hard-neg-ks",
        "1,2,4,8,16",
    ]
    if arm["include_random_init_control"]:
        command.append("--include-random-init-control")

    print(json.dumps({"arm": arm, "command": command}, indent=2))
    if args.dry_run:
        return
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repo_dir}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath else str(repo_dir)
    )
    subprocess.run(command, cwd=repo_dir, env=env, check=True)


if __name__ == "__main__":
    main()
