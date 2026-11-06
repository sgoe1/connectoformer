"""Build a per-seed score-matrix manifest for the SLURM array runner.

Mirrors ``build_uniform_auroc_manifest.py`` but the unit of work is
*one (split, seed) bundle*, not one checkpoint. Each manifest row
triggers one ``render_method_comparison.py`` call that scores Arbor +
all per-seed MLP/Connectoformer checkpoints on the same neuron subset.
The resulting npz is the canonical artifact every downstream metric
(uniform AUROC, masked AUROC, hit@k, calibration, etc.) is computed
from locally — no per-metric HPC roundtrips needed.

Output format (TSV):

    split  seed  npz_output  reference_checkpoint  methods

where ``methods`` is a ``;``-separated list of ``Label:kind:value``
strings exactly as ``render_method_comparison.py --method`` expects.
``reference_checkpoint`` is one of the per-seed checkpoints; it
determines the test split (all per-seed arms share the same split
because they all set ``random_seed=<seed>``).

Usage:
    python scripts/build_score_matrix_manifest.py \\
        --groups final_v3=Random,final_spatial_v4=Region,final_ball_v1=Ball \\
        --output scripts/score_matrix_manifest.tsv
"""

from __future__ import annotations

import argparse
import os
import re
import sys

# Re-use the checkpoint-discovery helpers from the uniform builder so
# the two manifests stay in lockstep on naming/job-id conventions.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_uniform_auroc_manifest import (  # noqa: E402
    DEFAULT_RESULTS_ROOT,
    _discover_checkpoint_path,
    _split_prefix,
    TRAINED_ARMS,
    ANALYTICALS,
)


_SEED_RE = re.compile(r"_seed(\d+)$")


def _parse_seed(run_name: str) -> int | None:
    m = _SEED_RE.search(run_name)
    return int(m.group(1)) if m else None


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
    parser.add_argument("--output-root", default="results/score_matrix",
                        help="Where each per-(split, seed) npz should land. "
                             "Filenames derived from group and seed.")
    parser.add_argument("--output", required=True,
                        help="Path to the TSV manifest.")
    parser.add_argument("--require-existing-checkpoints",
                        action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-analyticals",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Bundle analytical baselines (arbor, soma, "
                             "hemilineage) into every per-seed call. "
                             "These have no checkpoint cost — Arbor in "
                             "particular is needed for masked-metric "
                             "computation downstream.")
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

    fs_scan_cache = {}
    rows = []  # (split, seed, npz_output, ref_ckpt, methods_str)

    for group, split_label in group_split_pairs:
        prefix = _split_prefix(split_label)
        runs = list(api.runs(path=(f"{args.entity}/{args.project}"
                                   if args.entity else args.project),
                              filters={"group": group}))
        print(f"[{group}] {len(runs)} total runs", file=sys.stderr)

        # Bucket every run by (seed, arm_label, ckpt_path) so we can
        # produce one row per seed listing all checkpoints we resolved.
        per_seed: dict[int, list[tuple[str, str]]] = {}
        for arm_key, arm_label in TRAINED_ARMS:
            full_arm = f"{prefix}{arm_key}"
            arm_runs = [r for r in runs
                        if r.name.startswith(full_arm + "_seed")
                        and ("tokens_only" in arm_key
                             or "tokens" not in r.name)]
            for r in arm_runs:
                seed = _parse_seed(r.name)
                if seed is None:
                    continue
                ckpt = _discover_checkpoint_path(
                    r, args.results_root, fs_scan_cache=fs_scan_cache)
                if ckpt is None:
                    print(f"  WARN: {r.name}: cannot resolve checkpoint",
                          file=sys.stderr)
                    continue
                if (args.require_existing_checkpoints
                        and not os.path.exists(ckpt)):
                    print(f"  SKIP missing: {ckpt}", file=sys.stderr)
                    continue
                per_seed.setdefault(seed, []).append((arm_label, ckpt))

        if not per_seed:
            print(f"  WARN: no per-seed checkpoints resolved for "
                  f"group={group}", file=sys.stderr)
            continue

        for seed in sorted(per_seed):
            method_list = list(per_seed[seed])

            # Stable order for analyticals → checkpoints. Drop dup
            # arm-labels (rare but possible if a run was re-recorded).
            seen_labels = set()
            ordered_methods: list[tuple[str, str, str]] = []
            if args.include_analyticals:
                for ana_kind, ana_label in ANALYTICALS:
                    ordered_methods.append((ana_label, "analytical", ana_kind))
                    seen_labels.add(ana_label)
            for arm_label, ckpt in method_list:
                if arm_label in seen_labels:
                    continue
                seen_labels.add(arm_label)
                ordered_methods.append((arm_label, "checkpoint", ckpt))

            # Pick a reference checkpoint (any per-seed arm — they share
            # the test split via random_seed=<seed>).
            ref_ckpt = method_list[0][1]

            methods_str = ";".join(
                f"{lab}:{kind}:{val}" for lab, kind, val in ordered_methods)
            npz_path = os.path.join(args.output_root,
                                    f"{group}_seed{seed}.npz")

            rows.append((split_label, str(seed), npz_path, ref_ckpt,
                         methods_str))

    with open(args.output, "w") as f:
        f.write("# split\tseed\tnpz_output\treference_checkpoint\tmethods\n")
        for row in rows:
            f.write("\t".join(str(x) for x in row) + "\n")
    print(f"\nWrote {len(rows)} manifest entries to {args.output}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
