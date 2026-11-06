"""Discover checkpoints across our 5-seed sweep groups and emit a TSV
manifest the SLURM array runner consumes.

The runner needs, per task: ``label\\tsplit\\tcheckpoint\\toutput_json``.
This script queries wandb for the runs in each (group, arm) combo,
maps each run to its on-disk ``best.pt`` (using the SLURM job ID
recorded in run config), and writes one TSV line per checkpoint.

Analytical baselines are added at the bottom: each takes a
reference-checkpoint path (any one from that split) since
``eval_uniform_auroc.py`` needs a checkpoint to load the dataset and
test split.

Usage:
    python scripts/build_uniform_auroc_manifest.py \\
        --groups final_v3=Random,final_spatial_v4=Region,final_ball_v1=Ball \\
        --output scripts/uniform_auroc_manifest.tsv
"""

from __future__ import annotations

import argparse
import os
import sys

# Training runs land under <repo>/results/<SLURM_JOB_ID>_<group>/<run>/ by
# default (see scripts/run_morpho_sweep.slurm).
DEFAULT_RESULTS_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


# Method-arm name patterns we care about. The wandb run name is
# typically ``<arm-prefix>_seed<N>``; for spatial / ball we prefix the
# arm with ``spatial_inv_`` / ``ball_`` since the sweep configs do.
TRAINED_ARMS = [
    # --- Plain morphology / connectivity baselines ---
    ("mlp_token_stats_no_cond", "MLP (token stats)"),
    ("mlp_morpho",              "MLP (summary)"),
    ("mlp_token_stats_morpho",  "MLP (token stats + summary)"),
    ("connectoformer_tokens_only", "Connectoformer (tokens only)"),
    ("connectoformer_best",        "Connectoformer + summary"),
    # --- Soma-position-aware variants (from final_with_soma_v1) ---
    ("connectoformer_tokens_only_with_soma",
     "Connectoformer (tokens only) + soma"),
    ("connectoformer_best_with_soma",
     "Connectoformer + summary + soma"),
    # --- Late-fusion arbor variants (from final_with_soma_v1) ---
    # MLP fusion (the version that suffers from BCE/AUROC divergence).
    ("connectoformer_tokens_only_with_arbor",
     "Connectoformer (tokens only) + arbor (MLP fusion)"),
    ("connectoformer_best_with_arbor",
     "Connectoformer + summary + arbor (MLP fusion)"),
    # Fixed-prior penalty variants — log barrier and softplus hinge.
    ("connectoformer_best_with_arbor_logbarrier",
     "Connectoformer + summary + arbor (log barrier)"),
    ("connectoformer_best_with_arbor_softplus",
     "Connectoformer + summary + arbor (softplus)"),
    # --- MLP + arbor log-barrier (fairness baseline; from
    #     mlp_arbor_*_v1 groups). Same prior treatment as the
    #     Connectoformer logbarrier arms, on the strongest MLP.
    ("mlp_morpho_with_arbor_logbarrier",
     "MLP (summary) + arbor (log barrier)"),
]
# Order matters for prefix-matching in _discover_checkpoint_path consumers:
# more-specific arm names (e.g., connectoformer_best_with_arbor_logbarrier)
# must NOT be a prefix of less-specific ones (e.g., connectoformer_best),
# so we don't accidentally bucket logbarrier runs under "Connectoformer +
# summary". The "_seed" suffix on the matcher prevents that collision; do
# not remove it.
ANALYTICALS = [
    ("arbor_overlap",  "Arbor overlap"),
    ("soma_proximity", "Soma proximity"),
    ("hemilineage",    "Hemilineage"),
]


def _split_prefix(split_label: str) -> str:
    """Run names are prefixed differently per split — the spatial and
    ball training scripts add ``spatial_inv_`` / ``ball_`` so the
    grouped wandb runs are unambiguous."""
    s = split_label.lower()
    if s == "random":
        return ""
    if s == "region":
        return "spatial_inv_"
    if s == "ball":
        return "ball_"
    return ""


def _discover_checkpoint_path(run, results_root=DEFAULT_RESULTS_ROOT,
                              fs_scan_cache=None):
    """Reconstruct the on-disk checkpoint path from a wandb run.

    Standard convention: results land in
    ``<results_root>/<SLURM_JOB_ID>_<group>/<run_name>/best.pt``.

    Resolution order:
      1. Try ``slurm_job_id`` / ``SLURM_JOB_ID`` / ``job_id`` in run.config.
      2. Try ``out_dir`` / ``output_dir`` in run.config (some training
         scripts log the full output path directly).
      3. Filesystem fallback: glob ``<results_root>/*_<group>/`` and
         look for any directory containing ``<run_name>/best.pt``.

    fs_scan_cache: shared dict keyed by group → list of matching dirs,
    so we don't re-glob filesystem for every run in the same group.
    """
    # 1. Try config-logged job IDs.
    job_id = (run.config.get("slurm_job_id")
              or run.config.get("SLURM_JOB_ID")
              or run.config.get("job_id"))
    if job_id is not None:
        candidate = os.path.join(
            results_root, f"{job_id}_{run.group}", run.name, "best.pt")
        if os.path.exists(candidate):
            return candidate

    # 2. Try logged output paths.
    for k in ("out_dir", "output_dir", "save_dir", "checkpoint_dir"):
        v = run.config.get(k)
        if v and isinstance(v, str):
            candidate = os.path.join(v, "best.pt")
            if os.path.exists(candidate):
                return candidate

    # 3. Filesystem fallback — glob `<results_root>/*_<group>/`.
    import glob
    if fs_scan_cache is not None and run.group in fs_scan_cache:
        candidates = fs_scan_cache[run.group]
    else:
        # Match any prefix (job_id) followed by '_<group>' as the dir name.
        pattern = os.path.join(results_root, f"*_{run.group}")
        candidates = glob.glob(pattern)
        if fs_scan_cache is not None:
            fs_scan_cache[run.group] = candidates

    for parent in candidates:
        candidate = os.path.join(parent, run.name, "best.pt")
        if os.path.exists(candidate):
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", required=True,
                        help="Comma-separated <wandb_group>=<split_label> "
                             "pairs, e.g. "
                             "final_v3=Random,final_spatial_v4=Region,"
                             "final_ball_v1=Ball.")
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY"),
                        help="W&B entity (default: WANDB_ENTITY, else your "
                             "W&B default entity).")
    parser.add_argument("--project",
                        default=os.environ.get("WANDB_PROJECT", "connectoformer"),
                        help="W&B project (default: WANDB_PROJECT or "
                             "connectoformer).")
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT,
                        help="Directory holding training run outputs, used "
                             "to reconstruct on-disk checkpoint paths "
                             "(default: <repo>/results).")
    parser.add_argument("--output-root", default="results/uniform_auroc",
                        help="Where each per-checkpoint JSON should land. "
                             "Output filenames are derived from group / "
                             "arm / seed.")
    parser.add_argument("--output", required=True,
                        help="Path to the TSV manifest.")
    parser.add_argument("--require-existing-checkpoints",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="If true, drop manifest lines whose "
                             "checkpoint file doesn't exist on disk. "
                             "Useful when running locally.")
    args = parser.parse_args()

    try:
        import wandb
    except ImportError:
        sys.exit("wandb not installed; pip install wandb.")

    api = wandb.Api()
    group_split_pairs = []
    for pair in args.groups.split(","):
        g, _, s = pair.partition("=")
        if not g or not s:
            sys.exit(f"invalid --groups entry: {pair!r}")
        group_split_pairs.append((g.strip(), s.strip()))

    rows = []  # (label, split, checkpoint_path, output_json, kind, value)
    seen_paths = set()  # dedup duplicate wandb runs that resolve to the
                         # same on-disk checkpoint (common with retries).
    fs_scan_cache = {}  # group -> list of matching results dirs
    for group, split_label in group_split_pairs:
        prefix = _split_prefix(split_label)
        runs = list(api.runs(path=(f"{args.entity}/{args.project}"
                                   if args.entity else args.project),
                              filters={"group": group}))
        print(f"[{group}] {len(runs)} total runs", file=sys.stderr)
        # Group by arm prefix.
        for arm_key, arm_label in TRAINED_ARMS:
            full_arm = f"{prefix}{arm_key}"
            arm_runs = [r for r in runs
                        if r.name.startswith(full_arm + "_seed")
                        and ("tokens_only" in arm_key
                             or "tokens" not in r.name)]
            if not arm_runs:
                print(f"  WARN: no runs matched arm={full_arm} in "
                      f"group={group}", file=sys.stderr)
                continue
            for r in arm_runs:
                ckpt = _discover_checkpoint_path(
                    r, args.results_root, fs_scan_cache=fs_scan_cache)
                if ckpt is None:
                    print(f"  WARN: {r.name}: cannot resolve checkpoint "
                          f"(no slurm_job_id in config and no matching "
                          f"best.pt under {args.results_root}/"
                          f"*_{r.group}/)", file=sys.stderr)
                    continue
                if (args.require_existing_checkpoints
                        and not os.path.exists(ckpt)):
                    print(f"  SKIP missing: {ckpt}", file=sys.stderr)
                    continue
                if ckpt in seen_paths:
                    continue  # silent dedup
                seen_paths.add(ckpt)
                out_name = f"{group}_{r.name}.json"
                out_json = os.path.join(args.output_root, out_name)
                rows.append((arm_label, split_label, ckpt, out_json,
                             "checkpoint", ckpt))

        # Analytical baselines: one per (split × baseline). Need a
        # reference checkpoint from the same split so eval_uniform_auroc
        # can rebuild the dataset / split partition.
        ref_ckpt = next((row[2] for row in rows if row[1] == split_label),
                        None)
        if ref_ckpt is None:
            print(f"  WARN: no reference checkpoint discovered for "
                  f"split={split_label}; analyticals skipped",
                  file=sys.stderr)
            continue
        for ana_kind, ana_label in ANALYTICALS:
            out_name = f"{group}_{ana_kind}.json"
            out_json = os.path.join(args.output_root, out_name)
            rows.append((ana_label, split_label, ref_ckpt, out_json,
                         "analytical", ana_kind))

    # Write manifest.
    with open(args.output, "w") as f:
        f.write("# label\tsplit\tcheckpoint_or_ref\toutput_json\tkind\tvalue\n")
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"\nWrote {len(rows)} manifest entries to {args.output}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
