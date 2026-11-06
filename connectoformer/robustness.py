"""Shared robustness perturbation helpers and cache paths."""

from __future__ import annotations

import os

import numpy as np
import torch


BRANCH_PRUNE_CACHE_LEVELS = (0.05, 0.10, 0.20, 0.30)
BRANCH_PRUNE_CACHE_VERSION = "v2"
GAP_ERROR_CACHE_LEVELS = (0.05, 0.10, 0.20, 0.30)
GAP_ERROR_CACHE_VERSION = "v1"


def _level_tag(level: float) -> str:
    pct = int(round(float(level) * 100))
    return f"l{pct:02d}"


def get_branch_prune_cache_path(
    cache_dir: str,
    level: float,
    traversal_order: str = "bfs",
    max_segments: int = 32768,
    branch_feat_dim: int = 18,
    seed: int = 42,
    hierarchical_summary_tokens: int = 0,
) -> str:
    """Path for a cached branch-prune perturbation dataset view."""
    hier_suffix = f"_H{hierarchical_summary_tokens}" if hierarchical_summary_tokens > 0 else ""
    return os.path.join(
        cache_dir,
        "robustness",
        (
            f"branch_prune_{BRANCH_PRUNE_CACHE_VERSION}_"
            f"varlen_max{max_segments}_F{branch_feat_dim}{hier_suffix}_"
            f"{traversal_order}_{_level_tag(level)}_seed{seed}.pt"
        ),
    )


def get_gap_error_cache_path(
    cache_dir: str,
    level: float,
    traversal_order: str = "bfs",
    max_segments: int = 32768,
    branch_feat_dim: int = 18,
    seed: int = 42,
    hierarchical_summary_tokens: int = 0,
) -> str:
    """Path for a cached gap/split perturbation dataset view."""
    hier_suffix = f"_H{hierarchical_summary_tokens}" if hierarchical_summary_tokens > 0 else ""
    return os.path.join(
        cache_dir,
        "robustness",
        (
            f"gap_error_{GAP_ERROR_CACHE_VERSION}_"
            f"varlen_max{max_segments}_F{branch_feat_dim}{hier_suffix}_"
            f"{traversal_order}_{_level_tag(level)}_seed{seed}.pt"
        ),
    )


def _terminal_indices(parent_idx: torch.Tensor | None, n_tokens: int) -> torch.Tensor:
    """Return current leaf-token indices, excluding the root."""
    if parent_idx is not None and len(parent_idx) == n_tokens:
        is_parent = torch.zeros(n_tokens, dtype=torch.bool)
        for p in parent_idx:
            p_val = int(p)
            if 0 <= p_val < n_tokens:
                is_parent[p_val] = True
        terminal_idx = (~is_parent).nonzero(as_tuple=True)[0]
        terminal_idx = terminal_idx[terminal_idx > 0]
        return terminal_idx

    # Conservative fallback when no explicit tree is available.
    n_terminal = max(1, n_tokens // 3)
    terminal_idx = torch.arange(n_tokens - n_terminal, n_tokens, dtype=torch.long)
    return terminal_idx[terminal_idx > 0]


def _recompute_tree_metadata(parent_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompute path depths and child ranks from repaired parent indices."""
    n = int(parent_idx.shape[0])
    depths = torch.zeros(n, dtype=torch.long)
    child_idx = torch.zeros(n, dtype=torch.long)
    child_counts = {}

    for j in range(n):
        p = int(parent_idx[j])
        if p < 0:
            depths[j] = 0
            child_idx[j] = 0
            continue
        depths[j] = min(int(depths[p]) + 1, 31)
        rank = child_counts.get(p, 0)
        child_idx[j] = min(rank, 7)
        child_counts[p] = rank + 1

    return depths, child_idx


def _compute_subtree_sizes(parent_idx: torch.Tensor) -> torch.Tensor:
    """Compute subtree sizes for a rooted forest represented by parent indices."""
    n = int(parent_idx.shape[0])
    children = [[] for _ in range(n)]
    roots = []
    for j in range(n):
        p = int(parent_idx[j])
        if p >= 0:
            children[p].append(j)
        else:
            roots.append(j)

    subtree = torch.ones(n, dtype=torch.long)

    def _dfs(node: int) -> int:
        total = 1
        for child in children[node]:
            total += _dfs(child)
        subtree[node] = total
        return total

    for root in roots:
        _dfs(root)
    return subtree


def apply_varlen_keep_mask(
    node_features: torch.Tensor,
    keep_mask: torch.Tensor,
    path_depths: torch.Tensor | None = None,
    path_child_indices: torch.Tensor | None = None,
    parent_token_idx: torch.Tensor | None = None,
    token_type: torch.Tensor | None = None,
    summary_anchor_segment_idx: torch.Tensor | None = None,
    summary_level: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Remove tokens by keep_mask, repairing tree metadata."""
    keep_mask = keep_mask.to(dtype=torch.bool, device="cpu")
    n_old = int(keep_mask.shape[0])
    node_features = node_features[keep_mask]

    new_parent = None
    new_depths = None
    new_child_idx = None

    if parent_token_idx is not None and len(parent_token_idx) == n_old:
        parent_token_idx = parent_token_idx.to(dtype=torch.long, device="cpu")
        old_to_new = torch.full((n_old,), -1, dtype=torch.long)
        old_to_new[keep_mask] = torch.arange(int(keep_mask.sum()), dtype=torch.long)
        kept_set = set(keep_mask.nonzero(as_tuple=True)[0].tolist())
        kept_list = sorted(kept_set)
        new_parent = torch.full((len(kept_list),), -1, dtype=torch.long)
        for new_j, old_j in enumerate(kept_list):
            p = int(parent_token_idx[old_j]) if old_j < len(parent_token_idx) else -1
            visited = set()
            while p >= 0 and p not in kept_set:
                if p in visited:
                    p = -1
                    break
                visited.add(p)
                p = int(parent_token_idx[p]) if p < len(parent_token_idx) else -1
            new_parent[new_j] = old_to_new[p] if p >= 0 else -1
        new_depths, new_child_idx = _recompute_tree_metadata(new_parent)

    if path_depths is not None:
        if new_depths is not None:
            path_depths = new_depths.to(dtype=path_depths.dtype)
        else:
            path_depths = path_depths[keep_mask]
    if path_child_indices is not None:
        if new_child_idx is not None:
            path_child_indices = new_child_idx.to(dtype=path_child_indices.dtype)
        else:
            path_child_indices = path_child_indices[keep_mask]

    if token_type is not None:
        token_type = token_type[keep_mask]
    if summary_level is not None:
        summary_level = summary_level[keep_mask]
    if summary_anchor_segment_idx is not None:
        summary_anchor_segment_idx = summary_anchor_segment_idx.to(
            dtype=torch.long, device="cpu"
        )
        old_to_new = torch.full((n_old,), -1, dtype=torch.long)
        old_to_new[keep_mask] = torch.arange(int(keep_mask.sum()), dtype=torch.long)
        new_anchor = summary_anchor_segment_idx[keep_mask].clone()
        valid = (new_anchor >= 0) & (new_anchor < n_old)
        new_anchor[valid] = old_to_new[new_anchor[valid]]
        new_anchor[new_anchor < 0] = -1
        summary_anchor_segment_idx = new_anchor

    return (
        node_features,
        path_depths,
        path_child_indices,
        new_parent,
        token_type,
        summary_anchor_segment_idx,
        summary_level,
    )


def build_branch_prune_varlen_cache(
    varlen_data: dict,
    neuron_ids: list[int],
    frac: float,
    seed: int = 42,
) -> dict:
    """Build a cached branch-pruned varlen dataset view.

    The severity target is a fraction of total tokens per neuron, not a
    fraction of the initial terminal set. Pruning proceeds iteratively from
    the leaves inward until the target token budget is reached.
    """
    rng = np.random.RandomState(seed)
    node_features_list = []
    path_depths_list = []
    path_child_indices_list = []
    parent_token_idx_list = []
    token_type_list = [] if varlen_data.get("token_type_list") is not None else None
    summary_anchor_segment_idx_list = (
        [] if varlen_data.get("summary_anchor_segment_idx_list") is not None else None
    )
    summary_level_list = [] if varlen_data.get("summary_level_list") is not None else None
    seq_lengths = torch.zeros_like(varlen_data["seq_lengths"])

    total_before = 0
    total_after = 0

    for i, feats in enumerate(varlen_data["node_features_list"]):
        feats = feats.cpu()
        n = int(feats.shape[0])
        total_before += n
        depths = varlen_data["path_depths_list"][i].cpu()
        child_idx = varlen_data["path_child_indices_list"][i].cpu()
        parent_idx = varlen_data["parent_token_idx_list"][i].cpu()
        token_type = (
            varlen_data["token_type_list"][i].cpu()
            if varlen_data.get("token_type_list") is not None
            else None
        )
        summary_anchor = (
            varlen_data["summary_anchor_segment_idx_list"][i].cpu()
            if varlen_data.get("summary_anchor_segment_idx_list") is not None
            else None
        )
        summary_level = (
            varlen_data["summary_level_list"][i].cpu()
            if varlen_data.get("summary_level_list") is not None
            else None
        )

        (
            new_feats,
            new_depths,
            new_child,
            new_parent,
            new_token_type,
            new_summary_anchor,
            new_summary_level,
        ) = prune_varlen_branch_tokens(
            feats,
            frac=frac,
            rng=rng,
            path_depths=depths,
            path_child_indices=child_idx,
            parent_token_idx=parent_idx,
            token_type=token_type,
            summary_anchor_segment_idx=summary_anchor,
            summary_level=summary_level,
        )

        total_after += int(new_feats.shape[0])
        node_features_list.append(new_feats)
        path_depths_list.append(new_depths)
        path_child_indices_list.append(new_child)
        parent_token_idx_list.append(new_parent)
        if token_type_list is not None:
            token_type_list.append(new_token_type)
        if summary_anchor_segment_idx_list is not None:
            summary_anchor_segment_idx_list.append(new_summary_anchor)
        if summary_level_list is not None:
            summary_level_list.append(new_summary_level)
        seq_lengths[i] = int(new_feats.shape[0])

    out = {
        "perturbation": "branch_prune",
        "version": BRANCH_PRUNE_CACHE_VERSION,
        "level": float(frac),
        "seed": int(seed),
        "neuron_ids": np.asarray(neuron_ids, dtype=np.int64),
        "node_features_list": node_features_list,
        "path_depths_list": path_depths_list,
        "path_child_indices_list": path_child_indices_list,
        "parent_token_idx_list": parent_token_idx_list,
        "seq_lengths": seq_lengths,
        "tokens_before": int(total_before),
        "tokens_after": int(total_after),
        "actual_removed_frac": float(1.0 - (total_after / max(total_before, 1))),
    }
    if token_type_list is not None:
        out["token_type_list"] = token_type_list
    if summary_anchor_segment_idx_list is not None:
        out["summary_anchor_segment_idx_list"] = summary_anchor_segment_idx_list
    if summary_level_list is not None:
        out["summary_level_list"] = summary_level_list
    return out


def create_gap_error_varlen_tokens(
    node_features: torch.Tensor,
    frac: float,
    rng,
    path_depths: torch.Tensor | None = None,
    path_child_indices: torch.Tensor | None = None,
    parent_token_idx: torch.Tensor | None = None,
    token_type: torch.Tensor | None = None,
    summary_anchor_segment_idx: torch.Tensor | None = None,
    summary_level: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    float,
]:
    """Create a realistic split/gap error by severing one internal continuation.

    Keeps all tokens but disconnects one subtree from its parent, creating
    an orphaned fragment. This mimics a tracing split / missed continuation
    more faithfully than pure token deletion.
    """
    node_features = node_features.cpu()
    n = int(node_features.shape[0])
    if n <= 2 or frac <= 0:
        return (
            node_features.clone(),
            path_depths.clone() if path_depths is not None else None,
            path_child_indices.clone() if path_child_indices is not None else None,
            parent_token_idx.clone() if parent_token_idx is not None else None,
            token_type.clone() if token_type is not None else None,
            (
                summary_anchor_segment_idx.clone()
                if summary_anchor_segment_idx is not None else None
            ),
            summary_level.clone() if summary_level is not None else None,
            0.0,
        )

    if parent_token_idx is None or len(parent_token_idx) != n:
        return (
            node_features.clone(),
            path_depths.clone() if path_depths is not None else None,
            path_child_indices.clone() if path_child_indices is not None else None,
            parent_token_idx.clone() if parent_token_idx is not None else None,
            token_type.clone() if token_type is not None else None,
            (
                summary_anchor_segment_idx.clone()
                if summary_anchor_segment_idx is not None else None
            ),
            summary_level.clone() if summary_level is not None else None,
            0.0,
        )

    new_parent = parent_token_idx.clone().to(dtype=torch.long, device="cpu")
    subtree_sizes = _compute_subtree_sizes(new_parent)

    target = max(1, min(n - 1, int(round(n * frac))))
    candidate_idx = torch.arange(1, n, dtype=torch.long)  # never sever the first root
    if path_depths is not None and len(path_depths) == n:
        candidate_idx = candidate_idx[path_depths[candidate_idx] > 0]
    if len(candidate_idx) == 0:
        return (
            node_features.clone(),
            path_depths.clone() if path_depths is not None else None,
            path_child_indices.clone() if path_child_indices is not None else None,
            new_parent,
            token_type.clone() if token_type is not None else None,
            (
                summary_anchor_segment_idx.clone()
                if summary_anchor_segment_idx is not None else None
            ),
            summary_level.clone() if summary_level is not None else None,
            0.0,
        )

    candidate_sizes = subtree_sizes[candidate_idx]
    size_diff = (candidate_sizes - target).abs()
    best_diff = int(size_diff.min().item())
    tied = candidate_idx[size_diff == best_diff]
    cut_node = int(tied[int(rng.randint(len(tied)))])
    orphan_frac = float(subtree_sizes[cut_node].item() / max(n, 1))

    new_parent[cut_node] = -1
    new_depths, new_child = _recompute_tree_metadata(new_parent)
    return (
        node_features.clone(),
        new_depths.to(dtype=path_depths.dtype) if path_depths is not None else new_depths,
        new_child.to(dtype=path_child_indices.dtype) if path_child_indices is not None else new_child,
        new_parent,
        token_type.clone() if token_type is not None else None,
        (
            summary_anchor_segment_idx.clone()
            if summary_anchor_segment_idx is not None else None
        ),
        summary_level.clone() if summary_level is not None else None,
        orphan_frac,
    )


def build_gap_error_varlen_cache(
    varlen_data: dict,
    neuron_ids: list[int],
    frac: float,
    seed: int = 42,
) -> dict:
    """Build a cached split/gap-error varlen dataset view."""
    rng = np.random.RandomState(seed)
    node_features_list = []
    path_depths_list = []
    path_child_indices_list = []
    parent_token_idx_list = []
    token_type_list = [] if varlen_data.get("token_type_list") is not None else None
    summary_anchor_segment_idx_list = (
        [] if varlen_data.get("summary_anchor_segment_idx_list") is not None else None
    )
    summary_level_list = [] if varlen_data.get("summary_level_list") is not None else None
    seq_lengths = varlen_data["seq_lengths"].clone()
    orphan_fracs = []

    total_orphan_tokens = 0.0
    total_tokens = 0

    for i, feats in enumerate(varlen_data["node_features_list"]):
        feats = feats.cpu()
        n = int(feats.shape[0])
        total_tokens += n
        depths = varlen_data["path_depths_list"][i].cpu()
        child_idx = varlen_data["path_child_indices_list"][i].cpu()
        parent_idx = varlen_data["parent_token_idx_list"][i].cpu()
        token_type = (
            varlen_data["token_type_list"][i].cpu()
            if varlen_data.get("token_type_list") is not None
            else None
        )
        summary_anchor = (
            varlen_data["summary_anchor_segment_idx_list"][i].cpu()
            if varlen_data.get("summary_anchor_segment_idx_list") is not None
            else None
        )
        summary_level = (
            varlen_data["summary_level_list"][i].cpu()
            if varlen_data.get("summary_level_list") is not None
            else None
        )

        (
            new_feats,
            new_depths,
            new_child,
            new_parent,
            new_token_type,
            new_summary_anchor,
            new_summary_level,
            orphan_frac,
        ) = create_gap_error_varlen_tokens(
            feats,
            frac=frac,
            rng=rng,
            path_depths=depths,
            path_child_indices=child_idx,
            parent_token_idx=parent_idx,
            token_type=token_type,
            summary_anchor_segment_idx=summary_anchor,
            summary_level=summary_level,
        )

        total_orphan_tokens += orphan_frac * n
        orphan_fracs.append(orphan_frac)
        node_features_list.append(new_feats)
        path_depths_list.append(new_depths)
        path_child_indices_list.append(new_child)
        parent_token_idx_list.append(new_parent)
        if token_type_list is not None:
            token_type_list.append(new_token_type)
        if summary_anchor_segment_idx_list is not None:
            summary_anchor_segment_idx_list.append(new_summary_anchor)
        if summary_level_list is not None:
            summary_level_list.append(new_summary_level)

    out = {
        "perturbation": "gap_error",
        "version": GAP_ERROR_CACHE_VERSION,
        "level": float(frac),
        "seed": int(seed),
        "neuron_ids": np.asarray(neuron_ids, dtype=np.int64),
        "node_features_list": node_features_list,
        "path_depths_list": path_depths_list,
        "path_child_indices_list": path_child_indices_list,
        "parent_token_idx_list": parent_token_idx_list,
        "seq_lengths": seq_lengths,
        "mean_orphan_frac": float(np.mean(orphan_fracs)) if orphan_fracs else 0.0,
        "actual_orphan_frac": float(total_orphan_tokens / max(total_tokens, 1)),
    }
    if token_type_list is not None:
        out["token_type_list"] = token_type_list
    if summary_anchor_segment_idx_list is not None:
        out["summary_anchor_segment_idx_list"] = summary_anchor_segment_idx_list
    if summary_level_list is not None:
        out["summary_level_list"] = summary_level_list
    return out


def prune_varlen_branch_tokens(
    node_features: torch.Tensor,
    frac: float,
    rng,
    path_depths: torch.Tensor | None = None,
    path_child_indices: torch.Tensor | None = None,
    parent_token_idx: torch.Tensor | None = None,
    token_type: torch.Tensor | None = None,
    summary_anchor_segment_idx: torch.Tensor | None = None,
    summary_level: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Iteratively prune leaf tokens until a target fraction is removed."""
    node_features = node_features.cpu()
    n = int(node_features.shape[0])
    if n <= 1 or frac <= 0:
        return (
            node_features.clone(),
            path_depths.clone() if path_depths is not None else None,
            path_child_indices.clone() if path_child_indices is not None else None,
            parent_token_idx.clone() if parent_token_idx is not None else None,
            token_type.clone() if token_type is not None else None,
            (
                summary_anchor_segment_idx.clone()
                if summary_anchor_segment_idx is not None else None
            ),
            summary_level.clone() if summary_level is not None else None,
        )

    new_feats = node_features.clone()
    new_depths = path_depths.clone() if path_depths is not None else None
    new_child = path_child_indices.clone() if path_child_indices is not None else None
    new_parent = parent_token_idx.clone() if parent_token_idx is not None else None
    new_token_type = token_type.clone() if token_type is not None else None
    new_summary_anchor = (
        summary_anchor_segment_idx.clone()
        if summary_anchor_segment_idx is not None else None
    )
    new_summary_level = summary_level.clone() if summary_level is not None else None

    target_remove = min(max(n - 1, 0), int(round(n * frac)))
    removed = 0
    while target_remove > removed and int(new_feats.shape[0]) > 1:
        n_curr = int(new_feats.shape[0])
        terminal_idx = _terminal_indices(new_parent, n_curr)
        if len(terminal_idx) == 0:
            break
        n_prune = min(target_remove - removed, len(terminal_idx))
        prune_sel = rng.choice(len(terminal_idx), size=n_prune, replace=False)
        keep_mask = torch.ones(n_curr, dtype=torch.bool)
        keep_mask[terminal_idx[prune_sel]] = False
        (
            new_feats,
            new_depths,
            new_child,
            new_parent,
            new_token_type,
            new_summary_anchor,
            new_summary_level,
        ) = apply_varlen_keep_mask(
            new_feats,
            keep_mask,
            path_depths=new_depths,
            path_child_indices=new_child,
            parent_token_idx=new_parent,
            token_type=new_token_type,
            summary_anchor_segment_idx=new_summary_anchor,
            summary_level=new_summary_level,
        )
        removed += n_prune

    return (
        new_feats,
        new_depths,
        new_child,
        new_parent,
        new_token_type,
        new_summary_anchor,
        new_summary_level,
    )


def apply_cached_varlen_perturbation(
    dataset,
    cache: dict,
    expected_neuron_ids: list[int] | None = None,
) -> None:
    """Install a cached varlen perturbation view into a dataset in-place."""
    if not dataset.is_varlen:
        raise ValueError("Cached branch-prune perturbations require a varlen dataset")
    if expected_neuron_ids is not None:
        cache_ids = cache.get("neuron_ids")
        if cache_ids is None or list(map(int, cache_ids.tolist())) != list(map(int, expected_neuron_ids)):
            raise ValueError("Cached perturbation neuron order does not match dataset order")

    dataset._varlen_node_features = [x.clone() for x in cache["node_features_list"]]
    dataset._varlen_path_depths = [x.clone() for x in cache["path_depths_list"]]
    dataset._varlen_path_child_indices = [x.clone() for x in cache["path_child_indices_list"]]
    dataset._varlen_parent_token_idx = [x.clone() for x in cache["parent_token_idx_list"]]
    if "token_type_list" in cache:
        dataset._varlen_token_type = [x.clone() for x in cache["token_type_list"]]
    if "summary_anchor_segment_idx_list" in cache:
        dataset._varlen_summary_anchor_segment_idx = [
            x.clone() for x in cache["summary_anchor_segment_idx_list"]
        ]
    if "summary_level_list" in cache:
        dataset._varlen_summary_level = [
            x.clone() for x in cache["summary_level_list"]
        ]
    dataset.seq_lengths = cache["seq_lengths"].clone()
