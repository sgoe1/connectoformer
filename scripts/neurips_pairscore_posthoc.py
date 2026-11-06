#!/usr/bin/env python3
"""Fixed-checkpoint CPU analyses for three NeurIPS reviewer controls.

The script scores one deterministic pair panel once, saves the row-level
artifact, then derives:

* a prespecified fixed log-barrier beta/tau sensitivity grid;
* exact annotated source-type/target-type matched controls;
* prior-weighted precision/recall at fixed review fractions.

No model weights, thresholds, or pair definitions are selected from the
reported outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


DEFAULT_BETAS = (0.0, 0.25, 0.5, 1.0, 2.0)
DEFAULT_TAUS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
DEFAULT_REVIEW_FRACTIONS = (5e-4, 1e-3, 5e-3, 1e-2, 5e-2)


def apply_log_barrier_numpy(
    logits: np.ndarray,
    overlap: np.ndarray,
    beta: float,
    tau: float,
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply the model's one-sided fixed log-barrier in NumPy."""
    safe_overlap = np.maximum(np.asarray(overlap, dtype=np.float64), eps)
    log_ratio = np.log(safe_overlap / max(float(tau), eps))
    return np.asarray(logits, dtype=np.float64) + float(beta) * np.minimum(
        log_ratio, 0.0
    )


def prior_shift_probabilities(
    logits: np.ndarray,
    population_prior: float,
    training_prior: float = 0.5,
) -> np.ndarray:
    """Convert balanced-sample logits to probabilities under a new prior."""
    if not 0.0 < population_prior < 1.0:
        raise ValueError("population_prior must be in (0, 1)")
    if not 0.0 < training_prior < 1.0:
        raise ValueError("training_prior must be in (0, 1)")
    shift = np.log(population_prior / (1.0 - population_prior))
    shift -= np.log(training_prior / (1.0 - training_prior))
    adjusted = np.clip(np.asarray(logits, dtype=np.float64) + shift, -60, 60)
    return 1.0 / (1.0 + np.exp(-adjusted))


def weighted_review_points(
    labels: np.ndarray,
    scores: np.ndarray,
    population_prior: float,
    review_fractions: tuple[float, ...] = DEFAULT_REVIEW_FRACTIONS,
) -> list[dict]:
    """Estimate precision/recall when reviewing a fraction of candidates.

    Positives and negatives may be sampled at any case-control ratio. Each
    class is reweighted to its population mass before the ranking is scanned.
    """
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("weighted review metrics require both classes")

    weights = np.where(
        labels == 1,
        population_prior / n_pos,
        (1.0 - population_prior) / n_neg,
    )
    order = np.argsort(-scores, kind="stable")
    y = labels[order]
    w = weights[order]
    cumulative_mass = np.cumsum(w)
    cumulative_tp = np.cumsum(w * y)

    rows = []
    for fraction in review_fractions:
        if not 0.0 < fraction <= 1.0:
            raise ValueError("review fractions must be in (0, 1]")
        idx = int(np.searchsorted(cumulative_mass, fraction, side="left"))
        idx = min(idx, len(scores) - 1)
        selected_mass = float(cumulative_mass[idx])
        tp_mass = float(cumulative_tp[idx])
        rows.append(
            {
                "review_fraction": float(fraction),
                "selected_population_mass": selected_mass,
                "precision": tp_mass / selected_mass if selected_mass else 0.0,
                "recall": tp_mass / population_prior,
                "score_threshold": float(scores[order[idx]]),
            }
        )
    return rows


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_head(repo_dir: str) -> str:
    return subprocess.check_output(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True
    ).strip()


def _sample_base_panel(conn_target, n_pairs: int, seed: int):
    rng = np.random.default_rng(seed)
    pool = list(conn_target.test_pairs)
    n_pos = min(n_pairs, len(pool))
    pos_idx = rng.choice(len(pool), size=n_pos, replace=False)
    positives = [tuple(map(int, pool[i])) for i in pos_idx]

    partition = np.asarray(conn_target._test_neuron_indices, dtype=np.int64)
    partition_set = set(partition.tolist())
    uniform = conn_target._rejection_sample_negatives(
        n_pairs, np.random.default_rng(seed + 9001), partition
    )
    hard = conn_target._sample_hard_negatives(
        n_pairs,
        np.random.default_rng(seed + 41),
        partition_indices_set=partition_set,
    )
    return positives, list(map(tuple, uniform)), list(map(tuple, hard))


def _aligned_cell_types(conn_target):
    from connectoformer.loaders import load_eval_metadata_cache

    metadata = load_eval_metadata_cache()
    if metadata is None:
        raise FileNotFoundError(
            "eval_metadata_common.pt is required for exact type-pair controls"
        )
    metadata_ids = np.asarray(metadata["neuron_ids"], dtype=np.int64)
    metadata_types = np.asarray(metadata["cell_type_ids"], dtype=np.int32)
    type_by_root = dict(zip(metadata_ids.tolist(), metadata_types.tolist()))
    aligned = np.asarray(
        [type_by_root.get(int(root_id), -1) for root_id in conn_target.neuron_ids],
        dtype=np.int32,
    )
    return aligned, list(metadata.get("cell_type_names", []))


def _sample_type_matched_panel(
    conn_target,
    type_ids: np.ndarray,
    seed: int,
    min_support: int,
    max_per_group: int,
    max_pairs: int,
):
    groups = defaultdict(list)
    annotated_test_edges = 0
    for src, tgt in conn_target.test_pairs:
        key = (int(type_ids[src]), int(type_ids[tgt]))
        if key[0] < 0 or key[1] < 0:
            continue
        groups[key].append((int(src), int(tgt)))
        annotated_test_edges += 1

    eligible = [
        (key, pairs)
        for key, pairs in groups.items()
        if len(pairs) >= min_support
    ]
    eligible.sort(key=lambda item: (-len(item[1]), item[0]))

    test_indices = np.asarray(conn_target._test_neuron_indices, dtype=np.int64)
    by_type = defaultdict(list)
    for index in test_indices:
        type_id = int(type_ids[index])
        if type_id >= 0:
            by_type[type_id].append(int(index))

    rng = np.random.default_rng(seed)
    pos_lookup = conn_target._pos_set_directed
    used_negatives = set()
    positive_rows = []
    negative_rows = []
    group_records = []

    for key, group_positives in eligible:
        if len(positive_rows) >= max_pairs:
            break
        src_pool = by_type[key[0]]
        tgt_pool = by_type[key[1]]
        n_group = min(max_per_group, len(group_positives), max_pairs - len(positive_rows))
        chosen = rng.choice(len(group_positives), size=n_group, replace=False)
        selected_pos = [group_positives[i] for i in chosen]

        selected_neg = []
        attempts = 0
        max_attempts = max(1000, n_group * 200)
        while len(selected_neg) < n_group and attempts < max_attempts:
            src = int(rng.choice(src_pool))
            tgt = int(rng.choice(tgt_pool))
            pair = (src, tgt)
            if src != tgt and pair not in pos_lookup and pair not in used_negatives:
                selected_neg.append(pair)
                used_negatives.add(pair)
            attempts += 1
        if len(selected_neg) < min_support:
            continue

        keep = min(len(selected_pos), len(selected_neg))
        selected_pos = selected_pos[:keep]
        selected_neg = selected_neg[:keep]
        positive_rows.extend((src, tgt, key[0], key[1]) for src, tgt in selected_pos)
        negative_rows.extend((src, tgt, key[0], key[1]) for src, tgt in selected_neg)
        group_records.append(
            {
                "source_type_id": key[0],
                "target_type_id": key[1],
                "available_positive_edges": len(group_positives),
                "sampled_per_class": keep,
            }
        )

    coverage = {
        "annotated_test_edges": annotated_test_edges,
        "all_annotated_type_pairs": len(groups),
        "eligible_type_pairs": len(eligible),
        "evaluated_type_pairs": len(group_records),
        "sampled_positive_edges": len(positive_rows),
        "min_support": min_support,
        "max_per_group": max_per_group,
    }
    return positive_rows, negative_rows, group_records, coverage


def _build_arbor_scorer(bundle):
    from connectoformer.paths import FLYWIRE_DATA_DIR
    from connectoformer.baselines import (
        load_or_build_arbor_overlap_csr,
        make_arbor_overlap_scorer,
    )

    cfg = bundle["cfg"]
    conn_target = bundle["conn_target"]
    raw_soma = bundle.get("soma_positions_raw")
    if raw_soma is None:
        raise RuntimeError("raw soma positions are required for arbor overlap")
    resolution = int(getattr(cfg, "arbor_overlap_resolution", 128))
    cache_dir = getattr(cfg, "cache_dir", "") or str(FLYWIRE_DATA_DIR)
    swc_dir = (
        getattr(cfg, "swc_dir", "")
        or str(FLYWIRE_DATA_DIR / "sk_lod1_783_healed")
    )
    cache_path = os.path.join(cache_dir, f"arbor_overlap_R{resolution}.pt")
    csr = load_or_build_arbor_overlap_csr(
        neuron_ids=list(conn_target.neuron_ids),
        swc_dir=swc_dir,
        soma_positions_raw=raw_soma,
        grid_resolution=resolution,
        cache_path=cache_path,
        n_workers=0,
    )
    return make_arbor_overlap_scorer(csr), resolution, cache_path


def _score_rows(bundle, rows, device):
    from eval.render_method_comparison import _build_connectoformer_scorer

    indices = np.unique(
        np.asarray([(row[0], row[1]) for row in rows], dtype=np.int64).ravel()
    )
    scorer = _build_connectoformer_scorer(
        bundle["model"], bundle["cfg"], bundle["dataset"], indices, device
    )
    src = torch.as_tensor([row[0] for row in rows], dtype=torch.long)
    tgt = torch.as_tensor([row[1] for row in rows], dtype=torch.long)
    scores = np.empty(len(rows), dtype=np.float32)
    chunk = 2048
    for start in range(0, len(rows), chunk):
        end = min(start + chunk, len(rows))
        scores[start:end] = np.asarray(
            scorer(src[start:end], tgt[start:end]), dtype=np.float32
        )
        print(f"  scored {end:,}/{len(rows):,} pairs", flush=True)
    return scores


def _safe_metrics(labels, scores):
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "n_positive": int((labels == 1).sum()),
        "n_negative": int((labels == 0).sum()),
    }


def _beta_tau_grid(labels, logits, overlap, strata, betas, taus):
    results = []
    positives = strata == "positive"
    for negative_name in ("uniform_negative", "hard_negative"):
        mask = positives | (strata == negative_name)
        y = labels[mask]
        for beta in betas:
            for tau in taus:
                fused = apply_log_barrier_numpy(
                    logits[mask], overlap[mask], beta, tau
                )
                row = {
                    "negative_stratum": negative_name,
                    "beta": float(beta),
                    "tau": float(tau),
                }
                row.update(_safe_metrics(y, fused))
                results.append(row)
    return results


def _type_control(labels, logits, overlap, strata, src_types, tgt_types):
    mask = np.isin(strata, ("type_positive", "type_negative"))
    keys = sorted(set(zip(src_types[mask].tolist(), tgt_types[mask].tolist())))
    rows = []
    for source_type, target_type in keys:
        group = mask & (src_types == source_type) & (tgt_types == target_type)
        y = labels[group]
        if len(np.unique(y)) < 2:
            continue
        row = {
            "source_type_id": int(source_type),
            "target_type_id": int(target_type),
        }
        model_metrics = _safe_metrics(y, logits[group])
        arbor_metrics = _safe_metrics(y, overlap[group])
        row.update({f"model_{key}": value for key, value in model_metrics.items()})
        row.update({f"arbor_{key}": value for key, value in arbor_metrics.items()})
        rows.append(row)

    model_aurocs = np.asarray([row["model_auroc"] for row in rows])
    arbor_aurocs = np.asarray([row["arbor_auroc"] for row in rows])
    weights = np.asarray([row["model_n_positive"] for row in rows], dtype=np.float64)
    summary = {
        "n_evaluated_type_pairs": len(rows),
        "model_macro_auroc": float(model_aurocs.mean()) if len(rows) else None,
        "model_positive_weighted_auroc": (
            float(np.average(model_aurocs, weights=weights)) if len(rows) else None
        ),
        "arbor_macro_auroc": float(arbor_aurocs.mean()) if len(rows) else None,
        "model_minus_arbor_macro_auroc": (
            float((model_aurocs - arbor_aurocs).mean()) if len(rows) else None
        ),
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-pairs", type=int, default=32768)
    parser.add_argument("--n-type-pairs", type=int, default=16384)
    parser.add_argument("--type-min-support", type=int, default=20)
    parser.add_argument("--type-max-per-group", type=int, default=128)
    parser.add_argument("--population-prior", type=float, default=0.00019)
    parser.add_argument("--seed", type=int, default=20260725)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    from eval.utils import load_from_checkpoint

    print(f"Loading fixed checkpoint {args.checkpoint} on CPU")
    bundle = load_from_checkpoint(args.checkpoint, device=device)
    cfg = bundle["cfg"]
    if not getattr(cfg, "cross_attention_scorer", False):
        raise ValueError("pair-score post-hoc requires a Connectoformer checkpoint")
    bundle["model"].eval()

    positives, uniform, hard = _sample_base_panel(
        bundle["conn_target"], args.n_pairs, args.seed
    )
    type_ids, type_names = _aligned_cell_types(bundle["conn_target"])
    type_pos, type_neg, type_groups, type_coverage = _sample_type_matched_panel(
        bundle["conn_target"],
        type_ids,
        args.seed + 101,
        args.type_min_support,
        args.type_max_per_group,
        args.n_type_pairs,
    )

    rows = []
    for name, label, pairs in (
        ("positive", 1, positives),
        ("uniform_negative", 0, uniform),
        ("hard_negative", 0, hard),
    ):
        rows.extend(
            (src, tgt, label, name, int(type_ids[src]), int(type_ids[tgt]))
            for src, tgt in pairs
        )
    rows.extend(
        (src, tgt, 1, "type_positive", source_type, target_type)
        for src, tgt, source_type, target_type in type_pos
    )
    rows.extend(
        (src, tgt, 0, "type_negative", source_type, target_type)
        for src, tgt, source_type, target_type in type_neg
    )
    if not rows:
        raise RuntimeError("pair sampling produced no rows")

    print(f"Scoring {len(rows):,} fixed pairs")
    logits = _score_rows(bundle, rows, device)
    arbor_scorer, arbor_resolution, arbor_cache = _build_arbor_scorer(bundle)
    src = np.asarray([row[0] for row in rows], dtype=np.int64)
    tgt = np.asarray([row[1] for row in rows], dtype=np.int64)
    overlap = np.asarray(arbor_scorer(src, tgt), dtype=np.float32)
    labels = np.asarray([row[2] for row in rows], dtype=np.int8)
    strata = np.asarray([row[3] for row in rows])
    src_types = np.asarray([row[4] for row in rows], dtype=np.int32)
    tgt_types = np.asarray([row[5] for row in rows], dtype=np.int32)

    artifact_path = output_dir / "pair_scores.npz"
    np.savez_compressed(
        artifact_path,
        source_index=src,
        target_index=tgt,
        label=labels,
        stratum=strata,
        source_type_id=src_types,
        target_type_id=tgt_types,
        morphology_logit=logits,
        arbor_overlap=overlap,
    )

    beta_tau = _beta_tau_grid(
        labels, logits, overlap, strata, DEFAULT_BETAS, DEFAULT_TAUS
    )
    type_rows, type_summary = _type_control(
        labels, logits, overlap, strata, src_types, tgt_types
    )
    operating_mask = np.isin(strata, ("positive", "uniform_negative"))
    operating_labels = labels[operating_mask]
    operating_logits = logits[operating_mask]
    probabilities = prior_shift_probabilities(
        operating_logits, args.population_prior
    )
    operating = {
        "population_prior": args.population_prior,
        "training_prior": 0.5,
        "weighted_average_precision": float(
            average_precision_score(
                operating_labels,
                probabilities,
                sample_weight=np.where(
                    operating_labels == 1,
                    args.population_prior / int((operating_labels == 1).sum()),
                    (1.0 - args.population_prior)
                    / int((operating_labels == 0).sum()),
                ),
            )
        ),
        "review_points": weighted_review_points(
            operating_labels,
            operating_logits,
            args.population_prior,
        ),
        "candidate_count_full_test_partition": int(
            len(bundle["conn_target"]._test_neuron_indices)
            * (len(bundle["conn_target"]._test_neuron_indices) - 1)
        ),
        "sampling_resolution_warning": (
            "Tail estimates below roughly 5 / n_uniform are not reported."
        ),
    }
    for row in operating["review_points"]:
        row["estimated_review_count"] = int(
            round(
                row["review_fraction"]
                * operating["candidate_count_full_test_partition"]
            )
        )

    for row in type_rows:
        row["source_type_name"] = (
            type_names[row["source_type_id"]]
            if 0 <= row["source_type_id"] < len(type_names)
            else "unknown"
        )
        row["target_type_name"] = (
            type_names[row["target_type_id"]]
            if 0 <= row["target_type_id"] < len(type_names)
            else "unknown"
        )

    repo_dir = str(Path(__file__).resolve().parents[1])
    summary = {
        "schema_version": 1,
        "manifest": {
            "git_head": _git_head(repo_dir),
            "checkpoint": os.path.abspath(args.checkpoint),
            "checkpoint_sha256": _sha256(args.checkpoint),
            "seed": args.seed,
            "n_pairs_requested_per_base_stratum": args.n_pairs,
            "n_rows": len(rows),
            "arbor_resolution": arbor_resolution,
            "arbor_cache": arbor_cache,
            "pair_score_artifact": str(artifact_path),
        },
        "beta_tau_grid": {
            "betas": list(DEFAULT_BETAS),
            "taus": list(DEFAULT_TAUS),
            "rows": beta_tau,
        },
        "type_control": {
            "coverage": type_coverage,
            "sampling_groups": type_groups,
            "summary": type_summary,
            "rows": type_rows,
        },
        "operating_point": operating,
    }
    summary_path = output_dir / "posthoc_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {artifact_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
