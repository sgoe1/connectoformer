"""Compute AUROC and AP at ``hard_negative_frac=0.0`` for one checkpoint.

The default test eval (logged as ``eval/test_auroc`` during training)
samples balanced positives + 50% soma-KNN hard negatives + 50%
uniform negatives. That's a single point on the hardness sweep that
sits in an awkward middle regime where geometric overlap can still
look strong. To report the *Uniform AUROC* — the same balanced
positives but with negatives drawn purely uniformly from the
non-connected pair set — this script:

1. Loads a checkpoint (or instantiates an analytical scorer).
2. Forces ``conn_target.hard_negative_frac = 0.0``.
3. Samples ``--n-pos`` positives + ``--n-pos`` uniform negatives from
   the test split, with ``--n-trials`` resampling rounds for SE.
4. Computes per-trial AUROC and AP, aggregates mean ± SE.
5. Emits a small JSON next to a sidecar config so a separate
   aggregation step (across seeds) is trivial.

Run per-checkpoint, e.g. as a SLURM array over the 5 seeds of an arm:

    python eval/eval_uniform_auroc.py \\
        --checkpoint results/<arm>/seed<X>/best.pt \\
        --output-json results/uniform_auroc/<arm>_seed<X>.json \\
        --n-pos 8192 --n-trials 5

Or for an analytical baseline (no checkpoint loading):

    python eval/eval_uniform_auroc.py \\
        --analytical arbor_overlap \\
        --reference-checkpoint <any-headline-ckpt> \\
        --output-json results/uniform_auroc/arbor_overlap.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch


def _build_trained_scorer(checkpoint_path, bundle, dataset, conn_target,
                           encode_idx, device):
    """Build a (src, tgt) → np.ndarray scorer for a trained checkpoint.

    Dispatches to the same MLP / Connectoformer factories used by
    render_method_comparison so the scoring pipeline is identical and
    well-tested. The encode-once setup is the expensive step (~30s);
    the returned scorer is then cheap per call.
    """
    from eval.utils import load_config_from_checkpoint
    from eval.render_method_comparison import (
        _build_mlp_scorer, _build_connectoformer_scorer)
    ckpt_cfg, _, _ = load_config_from_checkpoint(checkpoint_path)
    mode = getattr(ckpt_cfg, "baseline_mode", "")
    if mode and mode.startswith("mlp"):
        return _build_mlp_scorer(checkpoint_path, dataset, conn_target,
                                 device)
    return _build_connectoformer_scorer(
        bundle["model"], bundle["cfg"], dataset, encode_idx, device)


def _build_analytical(name, dataset, conn_target, soma_raw, swc_dir,
                      cache_dir, neuroblast_ids):
    """Wrapper around render_method_comparison's analytical-scorer
    factory, kept inline so a one-checkpoint eval doesn't depend on
    that script being importable in every environment."""
    from eval.render_method_comparison import _build_analytical_scorer
    return _build_analytical_scorer(
        name, dataset, conn_target, soma_raw, neuroblast_ids,
        swc_dir=swc_dir, cache_dir=cache_dir)


def _score_pairs(scorer_fn, src, tgt, batch_size=8192):
    """Chunked scoring: scorer_fn(src_idx, tgt_idx) -> np.ndarray."""
    n = len(src)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        out[s:e] = np.asarray(scorer_fn(src[s:e], tgt[s:e]),
                               dtype=np.float32)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint",
                   help="Path to a trained model checkpoint.")
    g.add_argument("--analytical",
                   choices=("arbor_overlap", "hemilineage", "soma_proximity"),
                   help="Run an analytical baseline instead of a "
                        "trained checkpoint.")
    parser.add_argument("--reference-checkpoint",
                        help="Required when --analytical is used: path to "
                             "any compatible checkpoint, used only to load "
                             "the dataset / conn_target / split.")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--n-pos", type=int, default=8192)
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if --output-json already "
                             "exists. Default behavior is to skip "
                             "completed tasks so re-submitting the "
                             "SLURM array is idempotent.")
    args = parser.parse_args()

    if args.analytical and not args.reference_checkpoint:
        parser.error("--analytical requires --reference-checkpoint")

    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)

    # Skip-if-exists: re-running the same SLURM array later (e.g., to
    # finish tasks that didn't complete in a queue-limited submission)
    # should no-op on tasks that already wrote a valid JSON. Validate
    # the file is parseable + has the expected top-level keys before
    # treating as complete; otherwise rerun.
    if not args.force and os.path.exists(args.output_json):
        try:
            with open(args.output_json) as _f:
                _existing = json.load(_f)
            if all(k in _existing
                   for k in ("auroc_mean", "auroc_se",
                             "ap_mean", "ap_se")):
                print(f"Output JSON already exists with valid keys: "
                      f"{args.output_json}. Skipping (use --force to "
                      f"re-run).")
                return
            print(f"Existing JSON missing expected keys; re-running.")
        except Exception as e:
            print(f"Existing JSON unreadable ({e}); re-running.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bundle_ckpt = args.checkpoint or args.reference_checkpoint
    print(f"Loading {bundle_ckpt} on {device}")
    from eval.utils import load_from_checkpoint
    bundle = load_from_checkpoint(bundle_ckpt, device=device)
    cfg = bundle["cfg"]
    model = bundle["model"]
    dataset = bundle["dataset"]
    conn_target = bundle["conn_target"]
    soma_raw = bundle.get("soma_positions_raw") or getattr(
        dataset, "soma_positions", None)
    nb_ids = (dataset.neuroblast_ids.cpu().numpy()
              if hasattr(dataset, "neuroblast_ids") else None)

    # Force pure-uniform negatives — the whole point of this script.
    prev_frac = getattr(conn_target, "hard_negative_frac", None)
    conn_target.hard_negative_frac = 0.0
    print(f"hard_negative_frac: {prev_frac} -> 0.0 (pure uniform)")

    # Pre-sample one round of pairs to figure out which neurons need
    # encoding; the trained-scorer factories want this up front so the
    # encode-once step covers every neuron we'll ever score.
    print("Pre-sampling test pairs to determine encoding set...")
    pos_src0, pos_tgt0, neg_src0, neg_tgt0 = conn_target.sample_batch(
        args.n_pos * args.n_trials, args.n_pos * args.n_trials,
        device=device, split="test")
    encode_idx = np.unique(torch.cat(
        [pos_src0, pos_tgt0, neg_src0, neg_tgt0]).cpu().numpy())
    print(f"  {len(encode_idx)} unique neurons across all sampled pairs")

    if args.analytical:
        from connectoformer.paths import FLYWIRE_DATA_DIR
        scorer = _build_analytical(
            args.analytical, dataset, conn_target, soma_raw,
            swc_dir=getattr(cfg, "swc_dir", None) or str(
                FLYWIRE_DATA_DIR / "sk_lod1_783_healed"),
            cache_dir=getattr(cfg, "cache_dir", None) or str(FLYWIRE_DATA_DIR),
            neuroblast_ids=nb_ids,
        )
        method_label = args.analytical
    else:
        model.eval()
        print("Building trained scorer (encodes all relevant neurons "
              "once; this is the expensive step)...")
        scorer = _build_trained_scorer(
            args.checkpoint, bundle, dataset, conn_target, encode_idx,
            device)
        method_label = os.path.basename(os.path.dirname(args.checkpoint))
    score_fn = lambda src, tgt: _score_pairs(scorer, src, tgt)

    from sklearn.metrics import roc_auc_score, average_precision_score
    aurocs, aps, ns_pos, ns_neg = [], [], [], []
    for trial in range(args.n_trials):
        torch.manual_seed(args.seed + trial)
        np.random.seed(args.seed + trial)
        pos_src, pos_tgt, neg_src, neg_tgt = conn_target.sample_batch(
            args.n_pos, args.n_pos, device=device, split="test")
        src = torch.cat([pos_src, neg_src])
        tgt = torch.cat([pos_tgt, neg_tgt])
        y = np.concatenate([
            np.ones(len(pos_src), dtype=np.int8),
            np.zeros(len(neg_src), dtype=np.int8),
        ])
        scores = score_fn(src, tgt)
        au = float(roc_auc_score(y, scores))
        ap = float(average_precision_score(y, scores))
        aurocs.append(au)
        aps.append(ap)
        ns_pos.append(int(len(pos_src)))
        ns_neg.append(int(len(neg_src)))
        print(f"  trial {trial}: AUROC={au:.4f}  AP={ap:.4f}  "
              f"n_pos={len(pos_src)}  n_neg={len(neg_src)}")

    aurocs = np.array(aurocs)
    aps = np.array(aps)
    se = lambda a: float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0

    summary = {
        "method": method_label,
        "checkpoint": args.checkpoint or args.reference_checkpoint,
        "is_analytical": bool(args.analytical),
        "hard_negative_frac": 0.0,
        "n_pos_per_trial": int(np.mean(ns_pos)),
        "n_neg_per_trial": int(np.mean(ns_neg)),
        "n_trials": int(args.n_trials),
        "auroc_mean": float(aurocs.mean()),
        "auroc_se": se(aurocs),
        "ap_mean": float(aps.mean()),
        "ap_se": se(aps),
        "auroc_per_trial": aurocs.tolist(),
        "ap_per_trial": aps.tolist(),
    }
    with open(args.output_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nUniform AUROC (5-trial mean ± SE): "
          f"{summary['auroc_mean']:.4f} ± {summary['auroc_se']:.4f}")
    print(f"Uniform AP    (5-trial mean ± SE): "
          f"{summary['ap_mean']:.4f} ± {summary['ap_se']:.4f}")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
