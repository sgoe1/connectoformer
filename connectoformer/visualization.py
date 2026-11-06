"""Batch construction and diagnostic plots for the Morphology Encoder."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _build_batch_varlen(dataset, indices, device):
    """Build batch dict from variable-length dataset for given neuron indices.

    Pads per-neuron variable-length tensors to max-in-batch K.
    Returns same dict shape as _build_batch() — model sees identical format.

    Args:
        dataset: MorphologyDataset with is_varlen=True.
        indices: tensor, list, or range of neuron indices.
        device: target device.

    Returns:
        dict of tensors on device.
    """
    if isinstance(indices, torch.Tensor):
        idx_list = indices.cpu().tolist()
    elif isinstance(indices, range):
        idx_list = list(indices)
    else:
        idx_list = list(indices)

    B = len(idx_list)
    lengths = dataset.seq_lengths[idx_list]  # (B,)
    max_K = int(lengths.max().item())
    max_K = max(max_K, 1)  # avoid 0-length batch
    feat_dim = dataset._varlen_node_features[0].shape[-1] if len(dataset._varlen_node_features) > 0 else 15

    # Allocate padded tensors.
    node_features = torch.zeros(B, max_K, feat_dim)
    node_mask = torch.zeros(B, max_K, dtype=torch.bool)
    path_depths = torch.zeros(B, max_K, dtype=torch.long)
    path_child_indices = torch.zeros(B, max_K, dtype=torch.long)
    parent_token_idx = torch.full((B, max_K), -1, dtype=torch.long)
    token_type = torch.zeros(B, max_K, dtype=torch.long)

    for b, i in enumerate(idx_list):
        L = int(lengths[b].item())
        if L > 0:
            node_features[b, :L] = dataset._varlen_node_features[i][:L]
            node_mask[b, :L] = True
            path_depths[b, :L] = dataset._varlen_path_depths[i][:L]
            path_child_indices[b, :L] = dataset._varlen_path_child_indices[i][:L]
            parent_token_idx[b, :L] = dataset._varlen_parent_token_idx[i][:L]
            if dataset._varlen_token_type is not None:
                token_type[b, :L] = dataset._varlen_token_type[i][:L]

    batch = {
        "node_features": node_features.to(device),
        "node_mask": node_mask.to(device),
        "cable_length": dataset.cable_lengths[idx_list].to(device),
        "neuroblast_id": dataset.neuroblast_ids[idx_list].to(device),
        "nt_probs": dataset.nt_probs[idx_list].to(device),
        "soma_position": dataset.soma_positions[idx_list].to(device),
        "path_depths": path_depths.to(device),
        "path_child_indices": path_child_indices.to(device),
    }
    # Always include parent_token_idx (segment-tree structure).
    batch["parent_token_idx"] = parent_token_idx.to(device)
    if dataset._varlen_token_type is not None:
        batch["token_type"] = token_type.to(device)
    if dataset.flow_ids is not None:
        batch["flow_id"] = dataset.flow_ids[idx_list].to(device)
    if dataset.connectivity_tags is not None:
        batch["connectivity_tags"] = dataset.connectivity_tags[idx_list].to(device)
    if dataset.morpho_features is not None:
        batch["morpho_summary"] = dataset.morpho_features[idx_list].to(device)
    return batch


def _build_batch(dataset, indices, device):
    """Build batch dict from dataset for given neuron indices.

    Args:
        dataset: MorphologyDataset.
        indices: tensor or list of neuron indices.
        device: target device.

    Returns:
        dict of tensors on device.
    """
    # Dispatch to varlen builder when dataset uses variable-length sequences.
    if dataset.is_varlen:
        return _build_batch_varlen(dataset, indices, device)

    # Ensure indices are on CPU for indexing (dataset tensors may be on CPU).
    if isinstance(indices, torch.Tensor):
        idx = indices.cpu()
    else:
        idx = indices
    batch = {
        "node_features": dataset.node_features[idx],
        "node_mask": dataset.node_mask[idx],
        "cable_length": dataset.cable_lengths[idx],
        "neuroblast_id": dataset.neuroblast_ids[idx],
        "nt_probs": dataset.nt_probs[idx],
        "soma_position": dataset.soma_positions[idx],
    }
    if dataset.path_depths is not None:
        batch["path_depths"] = dataset.path_depths[idx]
    if dataset.path_child_indices is not None:
        batch["path_child_indices"] = dataset.path_child_indices[idx]
    if dataset.parent_token_idx is not None:
        batch["parent_token_idx"] = dataset.parent_token_idx[idx]
    if dataset.flow_ids is not None:
        batch["flow_id"] = dataset.flow_ids[idx]
    if dataset.connectivity_tags is not None:
        batch["connectivity_tags"] = dataset.connectivity_tags[idx]
    if dataset.morpho_features is not None:
        batch["morpho_summary"] = dataset.morpho_features[idx]
    # Skip .to() if dataset tensors are already on the target device.
    if dataset.node_features.device == device:
        return batch
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def plot_connectivity_diagnostics(
    model,
    dataset,
    conn_target,
    device: torch.device,
    save_dir: str,
    max_eval_pairs: int = 20000,
):
    """Generate connectivity diagnostic plots: score distribution, ROC, NB heatmap.

    Produces three separate files:
    - conn_score_distribution.png: positive vs negative score histograms
    - conn_roc_curve.png: ROC curve with AUC
    - conn_nb_heatmap.png: NB×NB predicted vs ground truth connectivity

    Args:
        model: trained MorphologyTransformer.
        dataset: MorphologyDataset.
        conn_target: connectivity target with train/test pairs.
        device: model device.
        save_dir: output directory.
        max_eval_pairs: max positive/negative pairs to evaluate.
    """
    import os
    from sklearn.metrics import roc_curve, auc

    if model.conn_scorer is None:
        print("Skipping connectivity diagnostics (no pooled scorer).")
        return
    if dataset.is_varlen or model.cfg.cross_attention_scorer:
        # The plots score pairs with the pooled scorer only, from padded
        # per-item batches; neither matches varlen / cross-attention models.
        print("Skipping connectivity diagnostics (pooled fixed-length models only).")
        return

    model.eval()
    M = len(dataset)

    # Encode all neurons and project to src/tgt embeddings.
    # We immediately project and delete raw embeddings to minimize peak GPU memory.
    from torch.utils.data import DataLoader
    E = model.cfg.embedding_dim
    all_emb = torch.empty(M, E, device=device, dtype=torch.float32)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    offset = 0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            emb, _ = model.encode(batch)
            B = emb.shape[0]
            all_emb[offset:offset + B] = emb.float()
            offset += B

    # Project once and free raw embeddings.
    with torch.no_grad():
        src_emb, tgt_emb = model.conn_scorer(all_emb)
    del all_emb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Gather test pairs and scores.
    test_pairs = conn_target.test_pairs
    n_pos = min(len(test_pairs), max_eval_pairs)
    rng = np.random.default_rng(42)
    if n_pos < len(test_pairs):
        sel = rng.choice(len(test_pairs), n_pos, replace=False)
        pos_pairs = [test_pairs[i] for i in sel]
    else:
        pos_pairs = list(test_pairs)

    pos_src = torch.tensor([p[0] for p in pos_pairs], dtype=torch.long, device=device)
    pos_tgt = torch.tensor([p[1] for p in pos_pairs], dtype=torch.long, device=device)

    # Negative pairs: random, excluding known positives.
    pos_set = getattr(conn_target, '_pos_set', set())
    n_neg = n_pos
    neg_src_list, neg_tgt_list = [], []
    while len(neg_src_list) < n_neg:
        batch_size = n_neg - len(neg_src_list) + n_neg // 4
        s = rng.integers(0, M, size=batch_size)
        t = rng.integers(0, M, size=batch_size)
        for si, ti in zip(s, t):
            if si != ti and (si, ti) not in pos_set and (ti, si) not in pos_set:
                neg_src_list.append(si)
                neg_tgt_list.append(ti)
                if len(neg_src_list) >= n_neg:
                    break

    neg_src = torch.tensor(neg_src_list, dtype=torch.long, device=device)
    neg_tgt = torch.tensor(neg_tgt_list, dtype=torch.long, device=device)

    # Compute scores from pre-projected src/tgt embeddings.
    with torch.no_grad():
        pos_scores = torch.sigmoid(model.conn_scorer.score(
            src_emb[pos_src], tgt_emb[pos_tgt])).cpu().numpy()
        neg_scores = torch.sigmoid(model.conn_scorer.score(
            src_emb[neg_src], tgt_emb[neg_tgt])).cpu().numpy()

    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    scores = np.concatenate([pos_scores, neg_scores])

    # --- Plot 1: Score Distribution ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(pos_scores, bins=60, alpha=0.6, color="#2ca02c", label="Connected", density=True)
    ax.hist(neg_scores, bins=60, alpha=0.6, color="#d62728", label="Not connected", density=True)
    ax.axvline(np.median(pos_scores), color="#2ca02c", linestyle="--", linewidth=1.5,
               label=f"Pos median={np.median(pos_scores):.3f}")
    ax.axvline(np.median(neg_scores), color="#d62728", linestyle="--", linewidth=1.5,
               label=f"Neg median={np.median(neg_scores):.3f}")
    ax.set_xlabel("Connectivity Score", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("Connectivity Score Distribution (Test Set)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(save_dir, "conn_score_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved score distribution: {path}")

    # --- Plot 2: ROC Curve ---
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color="#1f77b4", linewidth=2.0,
            label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("Connectivity ROC Curve (Test Set)", fontsize=12)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    path = os.path.join(save_dir, "conn_roc_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved ROC curve: {path}")

    # --- Plot 3: Neuron-level connectivity heatmap, grouped by NB ---
    nb_ids = dataset.neuroblast_ids.cpu().numpy()
    unique_nbs = np.unique(nb_ids)

    # Select top NB groups by neuron count, cap total neurons for readability.
    max_neurons_heatmap = 500
    nb_counts = {nb: int((nb_ids == nb).sum()) for nb in unique_nbs}
    sorted_nbs = sorted(nb_counts.keys(), key=lambda nb: -nb_counts[nb])

    # Pick top NB groups until we hit the neuron cap.
    selected_nbs = []
    total_selected = 0
    for nb in sorted_nbs:
        if total_selected + nb_counts[nb] > max_neurons_heatmap and selected_nbs:
            break
        selected_nbs.append(nb)
        total_selected += nb_counts[nb]

    # Build ordered neuron list: grouped by NB, sorted within each group.
    ordered_neurons = []
    group_boundaries = []  # (start_idx, nb_label) for separator lines
    for nb in selected_nbs:
        group_boundaries.append((len(ordered_neurons), str(nb)))
        neuron_idx = np.where(nb_ids == nb)[0]
        ordered_neurons.extend(neuron_idx.tolist())
    N_show = len(ordered_neurons)

    # Build ground truth matrix.
    pos_set_all = getattr(conn_target, '_pos_set', set())
    # If no _pos_set, build from all pairs.
    if not pos_set_all:
        for s, t in conn_target.train_pairs:
            pos_set_all.add((s, t))
        for s, t in conn_target.test_pairs:
            pos_set_all.add((s, t))

    neuron_set = set(ordered_neurons)
    local_idx = {n: i for i, n in enumerate(ordered_neurons)}

    gt_matrix = np.zeros((N_show, N_show), dtype=np.float32)
    for s, t in pos_set_all:
        if s in neuron_set and t in neuron_set:
            li, lj = local_idx[s], local_idx[t]
            gt_matrix[li, lj] = 1.0
            gt_matrix[lj, li] = 1.0

    # Build predicted score matrix from pre-projected src/tgt embeddings.
    pred_matrix = np.full((N_show, N_show), np.nan, dtype=np.float32)
    with torch.no_grad():
        neuron_tensor = torch.tensor(ordered_neurons, dtype=torch.long, device=device)
        sub_src = src_emb[neuron_tensor]  # (N_show, E)
        sub_tgt = tgt_emb[neuron_tensor]  # (N_show, E)

        # Score all pairs in chunks to avoid OOM.
        chunk_size = 256
        for i in range(0, N_show, chunk_size):
            i_end = min(i + chunk_size, N_show)
            n_i = i_end - i
            # Broadcast: (n_i, 1, E) vs (1, N_show, E) → (n_i, N_show)
            src_chunk = sub_src[i:i_end].unsqueeze(1)  # (n_i, 1, E)
            tgt_all = sub_tgt.unsqueeze(0)              # (1, N_show, E)
            chunk_scores = torch.sigmoid(
                model.conn_scorer.scorer(
                    src_chunk.expand(-1, N_show, -1).reshape(-1, sub_src.shape[-1]),
                    tgt_all.expand(n_i, -1, -1).reshape(-1, sub_tgt.shape[-1]),
                ).squeeze(-1)
            ).reshape(n_i, N_show).cpu().numpy()
            pred_matrix[i:i_end, :] = chunk_scores

    # Plot.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    im1 = ax1.imshow(gt_matrix, cmap="Blues", aspect="equal",
                     interpolation="nearest", vmin=0, vmax=1)
    ax1.set_title("Ground Truth Connections", fontsize=11)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    im2 = ax2.imshow(pred_matrix, cmap="Reds", aspect="equal",
                     interpolation="nearest", vmin=0, vmax=1)
    ax2.set_title("Predicted Connectivity Score", fontsize=11)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # Add NB group separators and labels.
    for ax in (ax1, ax2):
        tick_positions = []
        tick_labels = []
        for start, label in group_boundaries:
            ax.axhline(y=start - 0.5, color="black", linewidth=0.5, alpha=0.5)
            ax.axvline(x=start - 0.5, color="black", linewidth=0.5, alpha=0.5)
            # Label at group center.
            next_start = N_show
            idx = [s for s, _ in group_boundaries]
            bi = idx.index(start)
            if bi + 1 < len(idx):
                next_start = idx[bi + 1]
            center = (start + next_start) / 2.0
            tick_positions.append(center)
            tick_labels.append(f"NB{label}")
        if len(tick_positions) <= 20:
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_labels, rotation=90, fontsize=5)
            ax.set_yticks(tick_positions)
            ax.set_yticklabels(tick_labels, fontsize=5)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_xlabel("Neuron (grouped by NB)", fontsize=9)
        ax.set_ylabel("Neuron (grouped by NB)", fontsize=9)

    fig.suptitle(f"Neuron-level Connectivity ({N_show} neurons, "
                 f"{len(selected_nbs)} NB groups)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(save_dir, "conn_nb_heatmap.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved neuron-level heatmap: {path}")


def plot_eval_summary(
    strat_metrics: dict,
    meta_metrics: dict,
    save_path: str,
    title: str = "Evaluation Summary",
):
    """End-of-training summary figure with stratified and metadata eval results.

    Panels:
    1. Neuropil AUROC bar chart (sorted, colored by value).
    2. Distance-stratified AUROC bars (Q1-Q4) + cross-NB + hard-neg.
    3. Metadata metrics (type retrieval precision, tag AUROC, flow accuracy).

    Args:
        strat_metrics: dict from _evaluate_stratified().
        meta_metrics: dict from _evaluate_metadata().
        save_path: output image path.
        title: figure title.
    """
    has_np = any(k.startswith("np_") and k.endswith("_auroc")
                 for k in strat_metrics)
    has_dist = "dist_q1_auroc" in strat_metrics
    has_meta = bool(meta_metrics)

    n_panels = sum([has_np, has_dist, has_meta])
    if n_panels == 0:
        return

    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    panel_idx = 0

    # --- Panel 1: Neuropil AUROC bar chart ---
    if has_np:
        ax = axes[panel_idx]
        panel_idx += 1

        np_data = {}
        for k, v in strat_metrics.items():
            if k.startswith("np_") and k.endswith("_auroc"):
                region = k[3:-6]  # strip "np_" and "_auroc"
                np_data[region] = v

        # Sort by AUROC descending.
        sorted_items = sorted(np_data.items(), key=lambda x: -x[1])
        regions = [x[0] for x in sorted_items]
        aurocs = [x[1] for x in sorted_items]

        # Color by value: green > 0.8, yellow 0.6-0.8, red < 0.6.
        colors = []
        for a in aurocs:
            if a >= 0.8:
                colors.append("#2ca02c")
            elif a >= 0.6:
                colors.append("#ff7f0e")
            else:
                colors.append("#d62728")

        bars = ax.barh(range(len(regions)), aurocs, color=colors, alpha=0.8)
        ax.set_yticks(range(len(regions)))
        ax.set_yticklabels(regions, fontsize=6)
        ax.set_xlabel("AUROC", fontsize=9)
        ax.set_title("Connectivity AUROC by Neuropil", fontsize=10)
        ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.3)

        # Add mean line.
        mean_auroc = np.mean(aurocs)
        ax.axvline(mean_auroc, color="#1f77b4", linestyle="-", linewidth=1.5,
                   alpha=0.8, label=f"Mean={mean_auroc:.3f}")
        ax.legend(fontsize=8, loc="lower right")

    # --- Panel 2: Distance-stratified + summary AUROC bars ---
    if has_dist:
        ax = axes[panel_idx]
        panel_idx += 1

        bar_data = []
        bar_labels = []
        for k in ["dist_q1_auroc", "dist_q2_auroc", "dist_q3_auroc",
                   "dist_q4_auroc", "cross_nb_auroc", "hard_neg_auroc",
                   "overlap_hard_neg_auroc",
                   "weak_conn_auroc"]:
            if k in strat_metrics:
                label = k.replace("_auroc", "").replace("_", " ")
                bar_labels.append(label)
                bar_data.append(strat_metrics[k])

        if "syn_count_spearman" in strat_metrics:
            bar_labels.append("syn rho")
            bar_data.append(strat_metrics["syn_count_spearman"])

        colors = ["#1f77b4"] * len(bar_data)
        ax.bar(range(len(bar_data)), bar_data, color=colors, alpha=0.8)
        ax.set_xticks(range(len(bar_data)))
        ax.set_xticklabels(bar_labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_title("Stratified Evaluation", fontsize=10)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", alpha=0.3)

        # Value labels on bars.
        for i, v in enumerate(bar_data):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)

    # --- Panel 3: Metadata metrics ---
    if has_meta:
        ax = axes[panel_idx]
        panel_idx += 1

        bar_data = []
        bar_labels = []
        label_map = {
            "type_p@1": "type p@1",
            "type_p@5": "type p@5",
            "type_p@10": "type p@10",
            "tag_mean_auroc": "tag mean",
            "flow_accuracy": "flow acc",
            "flow_macro_f1": "flow F1",
        }
        for k in ["type_p@1", "type_p@5", "type_p@10",
                   "tag_mean_auroc", "flow_accuracy", "flow_macro_f1"]:
            if k in meta_metrics:
                bar_labels.append(label_map.get(k, k))
                bar_data.append(meta_metrics[k])

        # Also include individual tag AUROCs if present.
        for k, v in sorted(meta_metrics.items()):
            if k.startswith("tag_") and k.endswith("_auroc") and k != "tag_mean_auroc":
                tag_name = k[4:-6].replace("_", " ")
                bar_labels.append(tag_name)
                bar_data.append(v)

        colors = ["#9467bd"] * len(bar_data)
        ax.bar(range(len(bar_data)), bar_data, color=colors, alpha=0.8)
        ax.set_xticks(range(len(bar_data)))
        ax.set_xticklabels(bar_labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_title("Metadata Evaluation", fontsize=10)
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", alpha=0.3)

        for i, v in enumerate(bar_data):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved eval summary: {save_path}")


def plot_embedding_umap(
    embeddings: np.ndarray,
    cell_type_ids: np.ndarray,
    save_path: str,
    type_names: dict = None,
    min_type_count: int = 5,
    max_types_legend: int = 20,
    n_neighbors: int = 30,
    min_dist: float = 0.3,
    title: str = "Embedding UMAP — Colored by Cell Type",
):
    """UMAP projection of neuron embeddings colored by cell type.

    Args:
        embeddings: (M, E) float array of neuron embeddings.
        cell_type_ids: (M,) int array of cell type IDs (-1 = unknown).
        save_path: output image path.
        type_names: optional {int_id: str_name} mapping for legend labels.
        min_type_count: minimum neurons per type to color individually.
        max_types_legend: cap on legend entries (top types by count).
        n_neighbors: UMAP n_neighbors parameter.
        min_dist: UMAP min_dist parameter.
        title: figure title.
    """
    try:
        from umap import UMAP
    except ImportError:
        print("Skipping UMAP plot (umap-learn not installed: pip install umap-learn).")
        return

    M = len(embeddings)

    # L2-normalize for UMAP (cosine-like behavior with euclidean metric).
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    emb_norm = embeddings / norms

    print(f"  Computing UMAP ({M:,} neurons, {embeddings.shape[1]}D)...")
    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist,
                   n_components=2, random_state=42)
    coords = reducer.fit_transform(emb_norm)  # (M, 2)

    # Identify frequent types for coloring.
    known_mask = cell_type_ids >= 0
    type_ids, counts = np.unique(cell_type_ids[known_mask], return_counts=True)
    frequent_types = set(type_ids[counts >= min_type_count])

    # Sort frequent types by count (largest first) for legend ordering.
    type_count = dict(zip(type_ids, counts))
    sorted_types = sorted(frequent_types, key=lambda t: -type_count.get(t, 0))
    top_types = sorted_types[:max_types_legend]
    top_type_set = set(top_types)

    # Assign colors: top types get distinct colors, rest are gray.
    cmap = plt.cm.get_cmap("tab20", max(len(top_types), 1))
    type_to_color = {t: cmap(i) for i, t in enumerate(top_types)}

    colors = np.full((M, 4), [0.8, 0.8, 0.8, 0.15])  # gray, low alpha
    for i in range(M):
        tid = cell_type_ids[i]
        if tid in top_type_set:
            colors[i] = type_to_color[tid]
            colors[i, 3] = 0.6  # alpha for colored points

    # Build legend labels from type names if available, otherwise use IDs.
    if type_names is not None:
        type_labels = {t: type_names.get(t, f"type_{t}") for t in top_types}
    else:
        type_labels = {t: f"type_{t}" for t in top_types}

    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot gray (unknown/rare) first, then colored on top.
    gray_mask = np.array([cell_type_ids[i] not in top_type_set for i in range(M)])
    ax.scatter(coords[gray_mask, 0], coords[gray_mask, 1],
               c=colors[gray_mask], s=1, rasterized=True)

    # Plot each top type separately for legend.
    for t in top_types:
        mask = cell_type_ids == t
        n_in_type = int(mask.sum())
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=[type_to_color[t]], s=4, alpha=0.6,
                   label=f"{type_labels[t]} (n={n_in_type})",
                   rasterized=True)

    ax.set_xlabel("UMAP 1", fontsize=10)
    ax.set_ylabel("UMAP 2", fontsize=10)
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=6, loc="upper right", ncol=2, markerscale=3,
              framealpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])

    n_colored = int(sum(1 for i in range(M) if cell_type_ids[i] in top_type_set))
    n_gray = M - n_colored
    ax.text(0.02, 0.02,
            f"{M:,} neurons | {len(top_types)} types colored | "
            f"{n_gray:,} gray (unknown/rare)",
            transform=ax.transAxes, fontsize=7, va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    print(f"Saved UMAP embedding plot: {save_path}")
