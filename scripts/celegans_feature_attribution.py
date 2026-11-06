"""Fixed-checkpoint attribution for C. elegans cosine-rank inversion.

This diagnostic answers a narrow reviewer question: which branch-token feature
families make the transferred Drosophila embedding geometry anti-predictive on
C. elegans hard negatives? It does not retrain or tune a model. Each arm:

1. rebuilds the same worm branch tokens used by ``eval/celegans/evaluate.py``;
2. zeros one prespecified feature family at the checkpoint input;
3. re-encodes the same neurons and evaluates the same connectivity pairs; and
4. reports paired neuron-cluster bootstrap intervals for the AUROC change.

Family ablations are prespecified evidence. Single-dimension ablations on the
checkpoint that produced the reported 0.443 endpoint are exploratory
localization and are labeled accordingly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

# Support direct execution from ``scripts/`` without requiring callers to
# remember a PYTHONPATH prefix.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.celegans.connectivity_target import CelegansConnectivityTarget
from eval.celegans.evaluate import (
    _hard_neg_metrics,
    _load_celegans_morpho_summary,
    build_config,
    encode_all,
    evaluate_connectivity,
    evaluate_cosine,
    load_checkpoint,
)
from connectoformer.paths import CELEGANS_DATA_DIR
from connectoformer.data import (
    MorphologyDataset,
    build_branch_sequences,
    build_branch_sequences_varlen,
    build_growth_ordered_sequences,
)


CHECKPOINTS = (
    {
        "label": "submitted_pareto_v17",
        "path": "results/6750024_pareto_v17/bidir_hybrid/best.pt",
        "eval_mode": "faithful",
        "reference_summary": (
            "results/neurips_rebuttal_celegans_v1/"
            "submitted_pareto_v17__faithful__split42/celegans_summary.json"
        ),
        "run_dimensions": False,
    },
    {
        "label": "updated_pareto_v28",
        "path": (
            "results/7397288_pareto_v28/"
            "prox_hybrid_dense_k256_hier16_synsoft_sharp_rank01/best.pt"
        ),
        "eval_mode": "faithful",
        "reference_summary": (
            "results/neurips_rebuttal_celegans_v1/"
            "updated_pareto_v28__faithful__split42/celegans_summary.json"
        ),
        "run_dimensions": True,
    },
)

FEATURE_NAMES = (
    "local_direction_parent_axis",
    "local_direction_tangent_axis_1",
    "local_direction_tangent_axis_2",
    "normalized_segment_length",
    "path_length_over_total_cable",
    "tortuosity",
    "log_mean_radius",
    "log_node_count",
    "normalized_segment_depth",
    "normalized_strahler_order",
    "normalized_subtree_cable",
    "parent_relative_torsion",
    "parent_branch_angle",
    "sibling_angle",
    "terminal_indicator",
    "soma_relative_midpoint_x",
    "soma_relative_midpoint_y",
    "soma_relative_midpoint_z",
)

# These are the confirmatory feature-family interventions. They match the
# feature groups named in the rebuttal before this diagnostic was run.
PRIMARY_FAMILY_ABLATIONS = (
    {
        "name": "local_direction",
        "kind": "feature_dims",
        "dims": (0, 1, 2),
        "description": "Local-frame branch direction (features 0-2)",
    },
    {
        "name": "scalar_morphometrics",
        "kind": "feature_dims",
        "dims": tuple(range(3, 15)),
        "description": "Length, path, caliber, topology, and angle scalars (3-14)",
    },
    {
        "name": "absolute_midpoint",
        "kind": "feature_dims",
        "dims": (15, 16, 17),
        "description": "Soma-relative, extent-normalized branch midpoint (15-17)",
    },
    {
        "name": "tree_path_encoding",
        "kind": "tree_path",
        "description": "Learned depth and child-rank positional embeddings",
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--artifact-root", default=None)
    parser.add_argument("--data-dir", default=str(CELEGANS_DATA_DIR))
    parser.add_argument(
        "--output-root",
        default="results/neurips_rebuttal_celegans_attribution_v1",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        help="SWC tokenization workers; one avoids macOS sandbox semaphore limits.",
    )
    parser.add_argument("--hard-neg-ks", default="1,2,4,8,16")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260725)
    parser.add_argument(
        "--checkpoint-label",
        choices=("all", *(checkpoint["label"] for checkpoint in CHECKPOINTS)),
        default="all",
    )
    parser.add_argument(
        "--skip-dimensions",
        action="store_true",
        help="Run only the prespecified family-level panel.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(repo_dir: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def load_neuron_ids(names_path: Path) -> list[str]:
    with open(names_path, "r") as handle:
        return [row["name"] for row in csv.DictReader(handle)]


def load_coordinates(coord_path: Path, neuron_ids: list[str]) -> list[list[float]]:
    with open(coord_path, "r") as handle:
        by_name = {
            row["name"]: [float(row["x"]), float(row["y"]), float(row["z"])]
            for row in csv.DictReader(handle)
        }
    return [by_name.get(name, [0.0, 0.0, 0.0]) for name in neuron_ids]


def build_dataset(
    cfg,
    data_dir: Path,
    neuron_ids: list[str],
    device: torch.device,
    n_workers: int,
):
    """Reproduce the evaluator's C. elegans tokenization and dataset ordering."""
    swc_dir = data_dir / "swc"
    n_neurons = len(neuron_ids)
    if n_workers < 1:
        raise ValueError("n_workers must be at least one")
    varlen_data = None

    if cfg.use_branch_tokens and cfg.variable_length_branches:
        varlen_data = build_branch_sequences_varlen(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            max_segments=cfg.max_branch_segments,
            branch_feat_dim=cfg.branch_feat_dim,
            n_workers=n_workers,
            traversal_order=cfg.traversal_order,
            hierarchical_summary_tokens=cfg.hierarchical_summary_tokens,
        )
        seq_data = {
            "node_features": torch.zeros(n_neurons, 0, cfg.branch_feat_dim),
            "node_mask": torch.zeros(n_neurons, 0, dtype=torch.bool),
            "cable_lengths": varlen_data["cable_lengths"],
        }
        valid_mask = varlen_data["seq_lengths"] > 0
    elif cfg.use_branch_tokens:
        seq_data = build_branch_sequences(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            k_branches=cfg.k_branches,
            branch_feat_dim=cfg.branch_feat_dim,
            n_workers=n_workers,
            traversal_order=cfg.traversal_order,
        )
        valid_mask = seq_data["node_mask"].any(dim=1)
    else:
        seq_data = build_growth_ordered_sequences(
            neuron_ids=neuron_ids,
            swc_dir=str(swc_dir),
            k_nodes=cfg.k_nodes,
            node_feat_dim=cfg.node_feat_dim,
            n_workers=n_workers,
        )
        valid_mask = seq_data["node_mask"].any(dim=1)

    morpho_features = None
    if cfg.include_morpho_summary:
        morpho_features = _load_celegans_morpho_summary(
            neuron_ids=neuron_ids,
            swc_dir=swc_dir,
            n_workers=n_workers,
        )

    dataset = MorphologyDataset(
        node_features=seq_data["node_features"],
        node_mask=seq_data["node_mask"],
        cable_lengths=seq_data["cable_lengths"],
        neuroblast_ids=torch.zeros(n_neurons, dtype=torch.long),
        nt_probs=torch.zeros(n_neurons, 6),
        soma_positions=torch.zeros(n_neurons, 3),
        path_depths=seq_data.get("path_depths"),
        path_child_indices=seq_data.get("path_child_indices"),
        parent_token_idx=seq_data.get("parent_token_idx"),
        morpho_features=morpho_features,
    )
    if varlen_data is not None:
        dataset.setup_varlen(varlen_data, sort_by_length=False)
    dataset.to_device(device)
    return dataset, valid_mask


def snapshot_dataset(dataset) -> dict[str, Any]:
    """Capture mutable inputs so each ablation starts from an identical baseline."""
    snapshot = {
        "node_features": dataset.node_features.clone(),
        "path_depths": (
            dataset.path_depths.clone() if dataset.path_depths is not None else None
        ),
        "path_child_indices": (
            dataset.path_child_indices.clone()
            if dataset.path_child_indices is not None else None
        ),
        "morpho_features": (
            dataset.morpho_features.clone()
            if dataset.morpho_features is not None else None
        ),
    }
    if dataset.is_varlen:
        snapshot.update({
            "varlen_node_features": [
                features.clone() for features in dataset._varlen_node_features
            ],
            "varlen_path_depths": [
                values.clone() for values in dataset._varlen_path_depths
            ],
            "varlen_path_child_indices": [
                values.clone() for values in dataset._varlen_path_child_indices
            ],
        })
    return snapshot


def restore_dataset(dataset, snapshot: dict[str, Any]) -> None:
    dataset.node_features = snapshot["node_features"].clone()
    dataset.path_depths = (
        snapshot["path_depths"].clone()
        if snapshot["path_depths"] is not None else None
    )
    dataset.path_child_indices = (
        snapshot["path_child_indices"].clone()
        if snapshot["path_child_indices"] is not None else None
    )
    dataset.morpho_features = (
        snapshot["morpho_features"].clone()
        if snapshot["morpho_features"] is not None else None
    )
    if dataset.is_varlen:
        dataset._varlen_node_features = [
            features.clone() for features in snapshot["varlen_node_features"]
        ]
        dataset._varlen_path_depths = [
            values.clone() for values in snapshot["varlen_path_depths"]
        ]
        dataset._varlen_path_child_indices = [
            values.clone() for values in snapshot["varlen_path_child_indices"]
        ]


def feature_dim(dataset) -> int:
    if dataset.is_varlen:
        return int(dataset._varlen_node_features[0].shape[-1])
    return int(dataset.node_features.shape[-1])


def zero_feature_dims(dataset, dims: tuple[int, ...]) -> None:
    max_dim = feature_dim(dataset)
    missing = [dim for dim in dims if dim >= max_dim]
    if missing:
        raise ValueError(
            f"Feature dimensions {missing} unavailable for feature width {max_dim}"
        )
    if dataset.is_varlen:
        for features in dataset._varlen_node_features:
            features[:, list(dims)] = 0.0
    else:
        dataset.node_features[:, :, list(dims)] = 0.0


def apply_ablation(dataset, ablation: dict[str, Any]) -> None:
    kind = ablation["kind"]
    if kind == "composite":
        for component in ablation["components"]:
            apply_ablation(dataset, component)
        return
    if kind == "feature_dims":
        zero_feature_dims(dataset, tuple(ablation["dims"]))
        return
    if kind in ("tree_path", "path_depth", "path_child_rank"):
        zero_depth = kind in ("tree_path", "path_depth")
        zero_child = kind in ("tree_path", "path_child_rank")
        if dataset.is_varlen:
            if zero_depth:
                for values in dataset._varlen_path_depths:
                    values.zero_()
            if zero_child:
                for values in dataset._varlen_path_child_indices:
                    values.zero_()
        else:
            if zero_depth and dataset.path_depths is not None:
                dataset.path_depths.zero_()
            if zero_child and dataset.path_child_indices is not None:
                dataset.path_child_indices.zero_()
        return
    if kind == "morpho_summary":
        if dataset.morpho_features is None:
            raise ValueError("Checkpoint does not use morphology-summary conditioning")
        dataset.morpho_features.zero_()
        return
    raise ValueError(f"Unknown ablation kind: {kind}")


def score_margin(result: dict[str, Any], hard_neg_mask: np.ndarray, n_pos: int) -> dict:
    scores = np.asarray(result["scores"], dtype=np.float64)
    if len(scores) != n_pos + len(hard_neg_mask):
        raise ValueError("Pair scores are not aligned to the full connectivity target")
    pos_scores = scores[:n_pos]
    hard_scores = scores[n_pos:][hard_neg_mask]
    return {
        "positive_mean": float(pos_scores.mean()),
        "hard_negative_mean": float(hard_scores.mean()),
        "positive_minus_hard_negative_mean": float(
            pos_scores.mean() - hard_scores.mean()
        ),
        "positive_median": float(np.median(pos_scores)),
        "hard_negative_median": float(np.median(hard_scores)),
    }


def hard_neg_record(
    result: dict[str, Any],
    hard_neg_masks: dict[int, np.ndarray],
    n_pos: int,
) -> dict[str, dict[str, float]]:
    return {
        str(k): {
            **_hard_neg_metrics(result, mask, n_pos),
            **score_margin(result, mask, n_pos),
        }
        for k, mask in hard_neg_masks.items()
    }


def evaluate_variant(
    model,
    cfg,
    dataset,
    valid_mask: torch.Tensor,
    conn_target,
    hard_neg_masks: dict[int, np.ndarray],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, np.ndarray], torch.Tensor]:
    embeddings, conn_repr, hidden_states, _ = encode_all(
        model, dataset, device, cfg
    )
    cosine = evaluate_cosine(
        embeddings, conn_target, device, valid_mask=valid_mask
    )
    scorer = None
    if model.conn_scorer is not None:
        scorer = evaluate_connectivity(
            model, conn_repr, conn_target, device, valid_mask=valid_mask
        )
    n_pos = int(conn_target.n_pos)
    record = {
        "cosine": {
            "auroc": float(cosine["auroc"]),
            "avg_precision": float(cosine["avg_precision"]),
            "hard_neg": hard_neg_record(
                cosine, hard_neg_masks=hard_neg_masks, n_pos=n_pos
            ),
        },
        "scorer": {},
    }
    arrays = {"cosine": np.asarray(cosine["scores"], dtype=np.float64)}
    if scorer is not None:
        record["scorer"] = {
            "auroc": float(scorer["auroc"]),
            "avg_precision": float(scorer["avg_precision"]),
            "hard_neg": hard_neg_record(
                scorer, hard_neg_masks=hard_neg_masks, n_pos=n_pos
            ),
        }
        arrays["scorer"] = np.asarray(scorer["scores"], dtype=np.float64)
    del conn_repr, hidden_states
    return record, arrays, embeddings.detach().cpu()


def paired_neuron_bootstrap_delta(
    baseline_scores: np.ndarray,
    ablated_scores: np.ndarray,
    conn_target,
    hard_neg_mask: np.ndarray,
    n_neurons: int,
    n_replicates: int,
    seed: int,
) -> dict[str, float]:
    """Paired endpoint-cluster bootstrap for ablated-minus-baseline AUROC."""
    pos_src, pos_tgt, neg_src, neg_tgt = conn_target.get_all_pairs()
    pos_src = pos_src.cpu().numpy()
    pos_tgt = pos_tgt.cpu().numpy()
    neg_src = neg_src.cpu().numpy()[hard_neg_mask]
    neg_tgt = neg_tgt.cpu().numpy()[hard_neg_mask]
    src = np.concatenate([pos_src, neg_src])
    tgt = np.concatenate([pos_tgt, neg_tgt])
    labels = np.concatenate([
        np.ones(len(pos_src), dtype=np.int8),
        np.zeros(len(neg_src), dtype=np.int8),
    ])
    n_pos = int(conn_target.n_pos)
    baseline = np.concatenate([
        baseline_scores[:n_pos],
        baseline_scores[n_pos:][hard_neg_mask],
    ])
    ablated = np.concatenate([
        ablated_scores[:n_pos],
        ablated_scores[n_pos:][hard_neg_mask],
    ])
    observed = float(
        roc_auc_score(labels, ablated) - roc_auc_score(labels, baseline)
    )

    rng = np.random.default_rng(seed)
    probabilities = np.full(n_neurons, 1.0 / n_neurons)
    counts = rng.multinomial(
        n_neurons, probabilities, size=n_replicates
    )
    weights = counts[:, src] * counts[:, tgt]
    baseline_auc = weighted_auroc_batch(baseline, labels, weights)
    ablated_auc = weighted_auroc_batch(ablated, labels, weights)
    finite = np.isfinite(baseline_auc) & np.isfinite(ablated_auc)
    deltas = ablated_auc[finite] - baseline_auc[finite]
    if len(deltas) < max(100, n_replicates // 2):
        raise RuntimeError(
            f"Only {len(deltas)}/{n_replicates} valid bootstrap replicates"
        )
    lower, upper = np.quantile(deltas, [0.025, 0.975])
    return {
        "delta_auroc": observed,
        "ci95_low": float(lower),
        "ci95_high": float(upper),
        "bootstrap_replicates": int(len(deltas)),
        "bootstrap_seed": int(seed),
        "bootstrap_unit": "neuron_endpoint",
    }


def weighted_auroc_batch(
    scores: np.ndarray,
    labels: np.ndarray,
    sample_weights: np.ndarray,
) -> np.ndarray:
    """Compute exact weighted AUROC for many resamples with tied-score support."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    sample_weights = np.asarray(sample_weights, dtype=np.float64)
    if sample_weights.ndim != 2 or sample_weights.shape[1] != len(scores):
        raise ValueError("sample_weights must have shape (replicates, pairs)")
    if len(labels) != len(scores):
        raise ValueError("scores and labels must have equal length")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    sorted_weights = sample_weights[:, order]
    boundaries = np.flatnonzero(np.diff(sorted_scores) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [len(sorted_scores)]))

    numerator = np.zeros(sample_weights.shape[0], dtype=np.float64)
    negative_before = np.zeros(sample_weights.shape[0], dtype=np.float64)
    total_positive = np.zeros(sample_weights.shape[0], dtype=np.float64)
    for start, stop in zip(starts, stops):
        group_weights = sorted_weights[:, start:stop]
        group_labels = sorted_labels[start:stop]
        positive_weight = group_weights[:, group_labels == 1].sum(axis=1)
        negative_weight = group_weights[:, group_labels == 0].sum(axis=1)
        numerator += positive_weight * (
            negative_before + 0.5 * negative_weight
        )
        total_positive += positive_weight
        negative_before += negative_weight

    denominator = total_positive * negative_before
    auc = np.full(sample_weights.shape[0], np.nan, dtype=np.float64)
    valid = denominator > 0
    auc[valid] = numerator[valid] / denominator[valid]
    return auc


def build_ablation_panel(checkpoint: dict[str, Any], dataset) -> list[dict[str, Any]]:
    panel = [dict(ablation) for ablation in PRIMARY_FAMILY_ABLATIONS]
    panel.append({
        "name": "absolute_midpoint_plus_tree_path",
        "kind": "composite",
        "components": (
            {"kind": "feature_dims", "dims": (15, 16, 17)},
            {"kind": "tree_path"},
        ),
        "description": "Combined midpoint and tree-path interaction",
        "analysis_role": "targeted_interaction",
    })
    if dataset.morpho_features is not None:
        panel.append({
            "name": "morpho_summary_conditioning",
            "kind": "morpho_summary",
            "description": "SWC-derived 25D global morphology summary",
            "analysis_role": "secondary_diagnostic",
        })
    if checkpoint["run_dimensions"]:
        panel.extend({
            "name": f"feature_{dim:02d}",
            "kind": "feature_dims",
            "dims": (dim,),
            "description": FEATURE_NAMES[dim],
            "analysis_role": "exploratory_dimension",
        } for dim in range(min(feature_dim(dataset), len(FEATURE_NAMES))))
        panel.extend((
            {
                "name": "path_depth_only",
                "kind": "path_depth",
                "description": "Tree-depth positional embedding only",
                "analysis_role": "exploratory_dimension",
            },
            {
                "name": "path_child_rank_only",
                "kind": "path_child_rank",
                "description": "Child-rank positional embedding only",
                "analysis_role": "exploratory_dimension",
            },
        ))
    for ablation in panel:
        ablation.setdefault("analysis_role", "prespecified_family")
    return panel


def load_reference(reference_path: Path) -> dict[str, float]:
    with open(reference_path, "r") as handle:
        summary = json.load(handle)
    return {
        "cosine_k8": float(
            summary["hard_neg_sensitivity"]["8"]["cosine"]["hard_neg_auroc"]
        ),
        "scorer_k8": float(
            summary["hard_neg_sensitivity"]["8"]["scorer"]["hard_neg_auroc"]
        ),
    }


def verify_reference(
    baseline: dict[str, Any],
    expected: dict[str, float],
    tolerance: float = 1e-6,
) -> None:
    observed = {
        "cosine_k8": baseline["cosine"]["hard_neg"]["8"]["hard_neg_auroc"],
        "scorer_k8": baseline["scorer"]["hard_neg"]["8"]["hard_neg_auroc"],
    }
    for key, expected_value in expected.items():
        if abs(observed[key] - expected_value) > tolerance:
            raise RuntimeError(
                f"Baseline reproduction failed for {key}: "
                f"observed={observed[key]:.9f}, expected={expected_value:.9f}"
            )


def render_markdown(results: dict[str, Any]) -> str:
    lines = [
        "# C. elegans Fixed-Checkpoint Feature Attribution",
        "",
        "Zero replacement is a counterfactual sensitivity test, not a causal "
        "biological decomposition. Positive AUROC deltas mean that removing "
        "the feature family reduces or reverses the anti-predictive cosine ranking.",
        "",
    ]
    for label, checkpoint_result in results["checkpoints"].items():
        baseline = checkpoint_result["baseline"]
        base_cos = baseline["cosine"]["hard_neg"]["8"]["hard_neg_auroc"]
        base_scorer = baseline["scorer"]["hard_neg"]["8"]["hard_neg_auroc"]
        lines.extend([
            f"## {label}",
            "",
            f"Baseline K=8 cosine/scorer Hard Neg AUROC: "
            f"`{base_cos:.4f}/{base_scorer:.4f}`.",
            "",
            "| Intervention | Role | Cosine K=8 | Delta [95% CI] | "
            "Scorer K=8 | Scorer delta [95% CI] |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for row in checkpoint_result["ablations"]:
            cosine = row["metrics"]["cosine"]["hard_neg"]["8"]["hard_neg_auroc"]
            scorer = row["metrics"]["scorer"]["hard_neg"]["8"]["hard_neg_auroc"]
            cos_delta = row["paired_delta"]["cosine"]
            scorer_delta = row["paired_delta"]["scorer"]
            lines.append(
                f"| {row['description']} | {row['analysis_role']} | "
                f"{cosine:.4f} | {cos_delta['delta_auroc']:+.4f} "
                f"[{cos_delta['ci95_low']:+.4f}, {cos_delta['ci95_high']:+.4f}] | "
                f"{scorer:.4f} | {scorer_delta['delta_auroc']:+.4f} "
                f"[{scorer_delta['ci95_low']:+.4f}, "
                f"{scorer_delta['ci95_high']:+.4f}] |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_checkpoint(
    checkpoint: dict[str, Any],
    repo_dir: Path,
    artifact_root: Path,
    data_dir: Path,
    device: torch.device,
    hard_neg_ks: tuple[int, ...],
    bootstrap_replicates: int,
    bootstrap_seed: int,
    skip_dimensions: bool,
    n_workers: int,
) -> dict[str, Any]:
    checkpoint_path = artifact_root / checkpoint["path"]
    reference_path = artifact_root / checkpoint["reference_summary"]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)

    cfg = build_config(str(repo_dir / "configs/celegans_eval_config.py"))
    model, cfg = load_checkpoint(
        str(checkpoint_path), cfg, device, eval_mode=checkpoint["eval_mode"]
    )
    neuron_ids = load_neuron_ids(data_dir / "neuron_names.csv")
    coordinates = load_coordinates(data_dir / "coordinates.csv", neuron_ids)
    dataset, valid_mask = build_dataset(
        cfg, data_dir, neuron_ids, device, n_workers=n_workers
    )
    if not bool(valid_mask.all()):
        raise RuntimeError(
            "Attribution bootstrap currently requires every connectivity endpoint "
            "to have a valid SWC"
        )
    conn_target = CelegansConnectivityTarget(data_dir=str(data_dir))
    hard_neg_masks = {
        k: conn_target.get_hard_neg_mask(coordinates, knn_k=k)
        for k in hard_neg_ks
    }
    snapshot = snapshot_dataset(dataset)

    print(f"\n=== {checkpoint['label']}: baseline ===")
    baseline, baseline_arrays, baseline_embeddings = evaluate_variant(
        model, cfg, dataset, valid_mask, conn_target, hard_neg_masks, device
    )
    expected = load_reference(reference_path)
    verify_reference(baseline, expected)
    print(
        f"  Reproduced K=8 cosine/scorer: "
        f"{baseline['cosine']['hard_neg']['8']['hard_neg_auroc']:.6f}/"
        f"{baseline['scorer']['hard_neg']['8']['hard_neg_auroc']:.6f}"
    )

    panel = build_ablation_panel(checkpoint, dataset)
    if skip_dimensions:
        panel = [
            ablation for ablation in panel
            if ablation["analysis_role"] != "exploratory_dimension"
        ]
    rows = []
    for index, ablation in enumerate(panel):
        print(
            f"\n=== {checkpoint['label']}: "
            f"{index + 1}/{len(panel)} {ablation['name']} ==="
        )
        restore_dataset(dataset, snapshot)
        apply_ablation(dataset, ablation)
        metrics, arrays, embeddings = evaluate_variant(
            model, cfg, dataset, valid_mask, conn_target, hard_neg_masks, device
        )
        paired_delta = {}
        for metric_name in ("cosine", "scorer"):
            paired_delta[metric_name] = paired_neuron_bootstrap_delta(
                baseline_arrays[metric_name],
                arrays[metric_name],
                conn_target,
                hard_neg_masks[8],
                n_neurons=len(neuron_ids),
                n_replicates=bootstrap_replicates,
                seed=bootstrap_seed + index,
            )
        embedding_cosine = torch.nn.functional.cosine_similarity(
            baseline_embeddings, embeddings, dim=-1
        )
        rows.append({
            **ablation,
            "metrics": metrics,
            "paired_delta": paired_delta,
            "embedding_stability": {
                "mean_cosine_to_baseline": float(embedding_cosine.mean().item()),
                "min_cosine_to_baseline": float(embedding_cosine.min().item()),
            },
        })
        print(
            f"  K=8 cosine {metrics['cosine']['hard_neg']['8']['hard_neg_auroc']:.6f} "
            f"(delta {paired_delta['cosine']['delta_auroc']:+.6f})"
        )

    restore_dataset(dataset, snapshot)
    return {
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "eval_mode": checkpoint["eval_mode"],
        "reference_summary": str(reference_path.resolve()),
        "reference_reproduced": True,
        "token_feature_dim": feature_dim(dataset),
        "valid_neurons": int(valid_mask.sum().item()),
        "total_neurons": len(neuron_ids),
        "hard_neg_ks": list(hard_neg_ks),
        "baseline": baseline,
        "ablations": rows,
    }


def main() -> None:
    args = parse_args()
    repo_dir = Path(args.repo_dir).expanduser().resolve()
    artifact_root = (
        Path(args.artifact_root).expanduser().resolve()
        if args.artifact_root else repo_dir
    )
    data_dir = Path(args.data_dir).expanduser()
    if not data_dir.is_absolute():
        data_dir = repo_dir / data_dir
    output_root = Path(args.output_root).expanduser()
    if not output_root.is_absolute():
        output_root = repo_dir / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    output_json = output_root / "attribution_summary.json"
    if output_json.exists() and not args.force:
        raise SystemExit(f"Output exists; pass --force to replace: {output_json}")
    hard_neg_ks = tuple(
        sorted({int(value.strip()) for value in args.hard_neg_ks.split(",")})
    )
    if 8 not in hard_neg_ks:
        raise SystemExit("--hard-neg-ks must include the reviewer endpoint K=8")
    if args.bootstrap_replicates < 100:
        raise SystemExit("--bootstrap-replicates must be at least 100")
    device = resolve_device(args.device)

    selected = [
        checkpoint for checkpoint in CHECKPOINTS
        if args.checkpoint_label in ("all", checkpoint["label"])
    ]
    results = {
        "panel": "neurips_rebuttal_celegans_attribution_v1",
        "git_commit": git_head(repo_dir),
        "device": str(device),
        "zero_replacement_rationale": (
            "Zero is the neutral value for normalized continuous token features "
            "and the root index for tree-path embeddings; this matches existing "
            "model ablation conventions."
        ),
        "interpretation": (
            "Fixed-checkpoint counterfactual sensitivity, not independent causal "
            "biological effect size."
        ),
        "checkpoints": {},
    }
    for checkpoint in selected:
        results["checkpoints"][checkpoint["label"]] = run_checkpoint(
            checkpoint=checkpoint,
            repo_dir=repo_dir,
            artifact_root=artifact_root,
            data_dir=data_dir,
            device=device,
            hard_neg_ks=hard_neg_ks,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
            skip_dimensions=args.skip_dimensions,
            n_workers=args.n_workers,
        )
        with open(output_json, "w") as handle:
            json.dump(results, handle, indent=2)
        with open(output_root / "attribution_summary.md", "w") as handle:
            handle.write(render_markdown(results))

    print(render_markdown(results))
    print(f"JSON: {output_json}")


if __name__ == "__main__":
    main()
