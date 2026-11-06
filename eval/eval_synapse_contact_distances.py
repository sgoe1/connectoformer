"""Contact-distance histograms — sanity-check that predicted synapses
fall at plausible contact distances.

For every connected test pair $(a, b)$ we compute pairwise Euclidean
distances between every token-pair $(i, j)$ (one token on $a$, one on
$b$) using soma-centered token positions plus the absolute soma
positions, so the resulting distance is in real-world units (nm in
FlyWire). We then bin two distributions across all pairs:

- ``true``: distance at every cell where the synapse-label cache says
  there is a labeled synapse.
- ``pred``: distance at every cell predicted by the cross-attention
  scorer. ``Predicted`` is defined per-pair as the top-$N_{\\text{syn}}$
  cells by marginal similarity, where $N_{\\text{syn}}$ is the number
  of labeled synapses for that pair (so true and predicted have the
  same total count and the histograms compare *where* the model puts
  its predictions, not how many).

Reads:
- Histogram x-axis = contact distance in microns.
- Histogram y-axis = synapse count summed over all pairs.

Sanity check (``true`` histogram alone): real synapses should pile up
at short contact distances (\\$<\\$5 \\mu m typically). If the
distribution doesn't, something's wrong upstream (label cache, soma
positions, feature dims).

Architectural test (``pred`` vs ``true``): if predicted synapses spread
out to larger distances than true synapses, the model is hallucinating
connections at non-contact tokens — a real problem for the
synapse-localization claim.

Usage:
    python eval/eval_synapse_contact_distances.py \\
        --checkpoint <path> \\
        --output-dir results/figures/synapse_contact_distances \\
        --n-pairs 1000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch


def _token_positions_for_neuron(dataset, neuron_idx, K_eff):
    """Return (K_eff, 3) numpy array of soma-centered token positions
    for the given neuron, drawing from feature dims 15-17. Handles
    both varlen and fixed-length datasets."""
    if (getattr(dataset, "is_varlen", False)
            and getattr(dataset, "_varlen_node_features", None) is not None):
        feats = dataset._varlen_node_features[neuron_idx]
        if feats.numel() == 0 or feats.shape[-1] < 18:
            return np.zeros((K_eff, 3), dtype=np.float32)
        L = min(int(feats.shape[0]), K_eff)
        out = np.zeros((K_eff, 3), dtype=np.float32)
        out[:L] = feats[:L, 15:18].cpu().numpy().astype(np.float32)
        return out
    if hasattr(dataset, "node_features"):
        L = min(int(dataset.node_features.shape[1]), K_eff)
        out = np.zeros((K_eff, 3), dtype=np.float32)
        out[:L] = (dataset.node_features[neuron_idx, :L, 15:18]
                   .cpu().numpy().astype(np.float32))
        return out
    return np.zeros((K_eff, 3), dtype=np.float32)


def _plot_histograms(true_dists_um, pred_dists_um, output_path,
                     bins=None, dpi=200):
    """Two-panel histogram: true synapses (top), predicted (bottom),
    same x-axis bins."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if bins is None:
        max_d = max(np.percentile(true_dists_um, 99) if len(true_dists_um) else 50,
                     np.percentile(pred_dists_um, 99) if len(pred_dists_um) else 50)
        bins = np.linspace(0, max_d, 41)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), dpi=dpi, sharex=True)
    axes[0].hist(true_dists_um, bins=bins, color="#0a8a8f",
                 alpha=0.85, edgecolor="black", linewidth=0.4)
    axes[0].set_ylabel("# true synapses")
    axes[0].set_title(
        f"Ground-truth synapse contact distances "
        f"(n = {len(true_dists_um):,} pairs across all test connections)",
        fontsize=10)
    axes[0].grid(True, alpha=0.25, linewidth=0.5)
    if len(true_dists_um):
        med = np.median(true_dists_um)
        axes[0].axvline(med, color="black", linestyle="--", linewidth=1,
                        label=f"median = {med:.1f} µm")
        axes[0].legend(loc="upper right", frameon=False, fontsize=9)

    axes[1].hist(pred_dists_um, bins=bins, color="#d97706",
                 alpha=0.85, edgecolor="black", linewidth=0.4)
    axes[1].set_ylabel("# predicted synapses")
    axes[1].set_xlabel("Token-pair contact distance (µm)")
    axes[1].set_title(
        f"Predicted synapse contact distances "
        f"(top-$N_{{\\rm syn}}$ cells per pair, matched count)",
        fontsize=10)
    axes[1].grid(True, alpha=0.25, linewidth=0.5)
    if len(pred_dists_um):
        med = np.median(pred_dists_um)
        axes[1].axvline(med, color="black", linestyle="--", linewidth=1,
                        label=f"median = {med:.1f} µm")
        axes[1].legend(loc="upper right", frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def _plot_overlay(true_dists_um, pred_dists_um, output_path, bins=None,
                  dpi=200):
    """Single panel with both histograms overlaid for direct comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if bins is None:
        max_d = max(np.percentile(true_dists_um, 99) if len(true_dists_um) else 50,
                     np.percentile(pred_dists_um, 99) if len(pred_dists_um) else 50)
        bins = np.linspace(0, max_d, 41)

    fig, ax = plt.subplots(figsize=(8, 4), dpi=dpi)
    ax.hist(true_dists_um, bins=bins, alpha=0.55, color="#0a8a8f",
            label=f"true synapses (n={len(true_dists_um):,})",
            edgecolor="black", linewidth=0.3)
    ax.hist(pred_dists_um, bins=bins, alpha=0.55, color="#d97706",
            label=f"predicted synapses (n={len(pred_dists_um):,})",
            edgecolor="black", linewidth=0.3)
    ax.set_xlabel("Token-pair contact distance (µm)")
    ax.set_ylabel("Synapse count")
    ax.set_title("Predicted vs true synapse contact-distance distribution",
                 fontsize=11)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir",
                        default="results/figures/synapse_contact_distances")
    parser.add_argument("--n-pairs", type=int, default=1000)
    parser.add_argument("--encode-chunk-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unit-divisor", type=float, default=1000.0,
                        help="Divide raw soma-centered position units by "
                             "this to get microns. FlyWire SWCs are in nm "
                             "so the default is 1000.")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.checkpoint} on {device}")

    from eval.utils import load_from_checkpoint
    bundle = load_from_checkpoint(args.checkpoint, device=device)
    cfg = bundle["cfg"]
    model = bundle["model"]
    dataset = bundle["dataset"]
    conn_target = bundle["conn_target"]

    if not getattr(cfg, "cross_attention_scorer", False) or model.cross_scorer is None:
        print("No cross-attention scorer — exiting.")
        return
    model.eval()

    soma_positions = (
        dataset.soma_positions.cpu().numpy()
        if torch.is_tensor(dataset.soma_positions)
        else np.asarray(dataset.soma_positions))

    pos_src, pos_tgt, _, _ = conn_target.sample_batch(
        args.n_pairs, args.n_pairs, device=device, split="test")
    pos_src, pos_tgt = pos_src[:args.n_pairs], pos_tgt[:args.n_pairs]
    n_pairs = len(pos_src)
    print(f"Evaluating {n_pairs} test positive pairs")

    # Encode in chunks (same pattern as eval_synapse_localization_soft).
    all_idx = torch.unique(torch.cat([pos_src, pos_tgt]))
    from connectoformer.visualization import _build_batch
    encoded_h, encoded_mask = {}, {}
    chunk_size = max(1, int(args.encode_chunk_size))
    n_chunks = (len(all_idx) + chunk_size - 1) // chunk_size
    print(f"Encoding {len(all_idx)} unique neurons in {n_chunks} "
          f"chunks of {chunk_size}", flush=True)
    encode_start = time.time()
    for chunk_idx_id, ci in enumerate(range(0, len(all_idx), chunk_size)):
        chunk_idx = all_idx[ci:ci + chunk_size]
        batch_c = _build_batch(dataset, chunk_idx, device)
        with torch.no_grad():
            h_c, mask_c = model._encode_hidden_states(batch_c)
        h_c = h_c.detach().cpu()
        mask_c = mask_c.detach().cpu()
        for j, gi in enumerate(chunk_idx.tolist()):
            encoded_h[gi] = h_c[j]
            encoded_mask[gi] = mask_c[j]
        del h_c, mask_c, batch_c
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if (chunk_idx_id < 3 or chunk_idx_id % 5 == 0
                or chunk_idx_id == n_chunks - 1):
            elapsed = time.time() - encode_start
            avg = elapsed / (chunk_idx_id + 1)
            eta = avg * (n_chunks - chunk_idx_id - 1)
            print(f"  chunk {chunk_idx_id + 1}/{n_chunks}: "
                  f"avg {avg:.1f}s/chunk, eta {eta:.0f}s", flush=True)
    print(f"Encoding done in {time.time() - encode_start:.1f}s",
          flush=True)

    temperature = model.cross_scorer.log_temperature.exp()

    from connectoformer.synapse_node_labels import (
        load_evaluation_synapse_cache, lookup_pair_node_labels)
    syn_cache = load_evaluation_synapse_cache(cfg, dataset, conn_target.neuron_ids)

    true_dists, pred_dists = [], []
    n_skipped, n_with_syn = 0, 0
    score_start = time.time()

    for i in range(n_pairs):
        s_global = int(pos_src[i].item())
        t_global = int(pos_tgt[i].item())
        h_s = encoded_h[s_global].unsqueeze(0).to(device)
        h_t = encoded_h[t_global].unsqueeze(0).to(device)
        m_s = encoded_mask[s_global].unsqueeze(0).to(device)
        m_t = encoded_mask[t_global].unsqueeze(0).to(device)
        with torch.no_grad():
            h_s_ca, h_t_ca = model.cross_scorer._cross_attend_chunk(
                h_s, h_t, m_s, m_t)
            pre = torch.nn.functional.normalize(
                model.cross_scorer.pre_proj(h_s_ca), dim=-1)
            post = torch.nn.functional.normalize(
                model.cross_scorer.post_proj(h_t_ca), dim=-1)
            sim = (pre @ post.transpose(1, 2) * temperature).squeeze(0)
        K_s, K_t = int(m_s[0].sum()), int(m_t[0].sum())
        sim_valid = sim[:K_s, :K_t].cpu().numpy()

        # Synapse labels for this pair: pre_lab[k] / post_lab[k] are
        # *per-token* aggregates. We don't get the per-cell (i, j) label
        # matrix from lookup_pair_node_labels — the syn_cache stores
        # per-(pre_node, post_node) tuples directly. Recover the cell
        # set by re-walking the cache with both directions.
        try:
            cell_pairs = _lookup_synapse_cell_pairs(
                syn_cache, s_global, t_global, K_s, K_t)
        except Exception as e:
            if i == 0:
                print(f"  WARN: synapse cell lookup failed: {e}")
            cell_pairs = None
        if not cell_pairs:
            n_skipped += 1
            continue
        n_with_syn += 1

        # Token positions in absolute coords.
        pos_a_local = _token_positions_for_neuron(dataset, s_global, K_s)
        pos_b_local = _token_positions_for_neuron(dataset, t_global, K_t)
        pos_a_abs = pos_a_local + soma_positions[s_global][None, :]
        pos_b_abs = pos_b_local + soma_positions[t_global][None, :]

        # Pairwise distance (K_s, K_t).
        diff = pos_a_abs[:, None, :] - pos_b_abs[None, :, :]
        dist_um = np.linalg.norm(diff, axis=-1) / args.unit_divisor

        # True synapses → distance at each (i, j) in cell_pairs.
        for (pi, pj) in cell_pairs:
            if pi < K_s and pj < K_t:
                true_dists.append(float(dist_um[pi, pj]))

        # Predicted synapses: top-N_syn cells by similarity, where
        # N_syn = len(cell_pairs).
        n_syn = len(cell_pairs)
        flat = sim_valid.flatten()
        top_idx = np.argpartition(-flat, min(n_syn, len(flat) - 1))[:n_syn]
        pi_arr, pj_arr = np.unravel_index(top_idx, sim_valid.shape)
        for pi, pj in zip(pi_arr, pj_arr):
            pred_dists.append(float(dist_um[pi, pj]))

        if (i + 1) % 100 == 0:
            elapsed = time.time() - score_start
            print(f"  scored {i + 1}/{n_pairs} pairs "
                  f"({elapsed:.0f}s, "
                  f"{n_with_syn} with labels, {n_skipped} skipped)",
                  flush=True)

    print(f"\nCollected {len(true_dists):,} true synapse distances and "
          f"{len(pred_dists):,} predicted synapse distances "
          f"across {n_with_syn} pairs.")

    if len(true_dists) == 0:
        print("No synapses recovered — exiting.")
        return

    true_arr = np.asarray(true_dists)
    pred_arr = np.asarray(pred_dists)
    summary = {
        "checkpoint": args.checkpoint,
        "n_pairs_evaluated": int(n_with_syn),
        "n_pairs_skipped": int(n_skipped),
        "n_true_synapses": int(len(true_arr)),
        "n_predicted_synapses": int(len(pred_arr)),
        "true_distance_um_median": float(np.median(true_arr)),
        "true_distance_um_p10": float(np.percentile(true_arr, 10)),
        "true_distance_um_p90": float(np.percentile(true_arr, 90)),
        "pred_distance_um_median": float(np.median(pred_arr)),
        "pred_distance_um_p10": float(np.percentile(pred_arr, 10)),
        "pred_distance_um_p90": float(np.percentile(pred_arr, 90)),
        "frac_true_within_5um": float((true_arr <= 5.0).mean()),
        "frac_pred_within_5um": float((pred_arr <= 5.0).mean()),
    }
    with open(os.path.join(args.output_dir,
                            "contact_distance_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Contact distance summary ===")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  {k:>30}: {v:.3f}")
        else:
            print(f"  {k:>30}: {v}")

    _plot_histograms(true_arr, pred_arr,
                     os.path.join(args.output_dir,
                                   "contact_distance_histograms.png"))
    _plot_overlay(true_arr, pred_arr,
                  os.path.join(args.output_dir,
                                "contact_distance_overlay.png"))
    np.savez(os.path.join(args.output_dir, "contact_distance_data.npz"),
             true_dists_um=true_arr,
             pred_dists_um=pred_arr)
    print(f"\nWrote raw arrays to "
          f"{os.path.join(args.output_dir, 'contact_distance_data.npz')}")


def _lookup_synapse_cell_pairs(syn_cache, src_idx, tgt_idx, K_s, K_t):
    """Recover the set of (pre_token_idx, post_token_idx) cells flagged
    as synapses for one pair, by querying the synapse-label cache in
    both directed orderings (the cache stores directed (pre, post)
    keys; the connectivity target is undirected, so a query pair may
    match in either direction)."""
    M = syn_cache["M_MAX"]
    pair_keys = syn_cache["pair_keys"]
    pair_offsets = syn_cache["pair_offsets"]
    pre_nodes = syn_cache["pre_node_idx"]
    post_nodes = syn_cache["post_node_idx"]

    out = []
    for fwd_src, fwd_tgt, swap in [(src_idx, tgt_idx, False),
                                    (tgt_idx, src_idx, True)]:
        query = fwd_src * M + fwd_tgt
        pos = int(torch.searchsorted(pair_keys, torch.tensor(query)))
        if pos < len(pair_keys) and int(pair_keys[pos]) == query:
            start = int(pair_offsets[pos])
            end = int(pair_offsets[pos + 1])
            for k in range(start, end):
                pi = int(pre_nodes[k])
                pj = int(post_nodes[k])
                # In the reverse direction, the cache's pre is our post.
                if swap:
                    pi, pj = pj, pi
                if pi < K_s and pj < K_t:
                    out.append((pi, pj))
            if out:
                return out
    return out


if __name__ == "__main__":
    main()
