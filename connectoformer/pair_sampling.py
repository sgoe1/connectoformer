"""Shared pair-sampling utilities for trainer and baselines."""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def filter_pairs_by_excluded_neurons(
    pos_src: torch.Tensor,
    pos_tgt: torch.Tensor,
    neg_src: torch.Tensor,
    neg_tgt: torch.Tensor,
    excluded: set[int],
    syn_counts: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Drop sampled pairs that touch excluded neurons."""
    if not excluded:
        return pos_src, pos_tgt, neg_src, neg_tgt, syn_counts

    device = pos_src.device
    pos_keep = torch.tensor(
        [(int(s) not in excluded and int(t) not in excluded)
         for s, t in zip(pos_src.tolist(), pos_tgt.tolist())],
        dtype=torch.bool,
        device=device,
    )
    neg_keep = torch.tensor(
        [(int(s) not in excluded and int(t) not in excluded)
         for s, t in zip(neg_src.tolist(), neg_tgt.tolist())],
        dtype=torch.bool,
        device=device,
    )
    pos_src = pos_src[pos_keep]
    pos_tgt = pos_tgt[pos_keep]
    neg_src = neg_src[neg_keep]
    neg_tgt = neg_tgt[neg_keep]
    if syn_counts is not None:
        syn_counts = syn_counts[pos_keep]
    return pos_src, pos_tgt, neg_src, neg_tgt, syn_counts


def cap_sampled_pairs_to_neuron_budget(
    pos_src: torch.Tensor,
    pos_tgt: torch.Tensor,
    neg_src: torch.Tensor,
    neg_tgt: torch.Tensor,
    max_neurons: int,
    syn_counts: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Cap sampled pairs by unique-neuron budget.

    Reserves half the neuron budget for positives and half for negatives so
    the resulting batch preserves a non-degenerate class mix.

    Returns the filtered pair tensors plus the sorted subset of kept neuron ids.
    """
    device = pos_src.device
    if len(pos_src) == 0 and len(neg_src) == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return pos_src, pos_tgt, neg_src, neg_tgt, syn_counts, empty

    all_neuron_ids = torch.cat([pos_src, pos_tgt, neg_src, neg_tgt])
    subset_idx = torch.unique(all_neuron_ids)
    if max_neurons <= 0 or len(subset_idx) <= max_neurons:
        return pos_src, pos_tgt, neg_src, neg_tgt, syn_counts, subset_idx

    kept_neurons: set[int] = set()
    pos_keep_idx: list[int] = []
    neg_keep_idx: list[int] = []
    pos_budget = max_neurons // 2
    total_budget = max_neurons

    for i in range(len(pos_src)):
        s, t = int(pos_src[i]), int(pos_tgt[i])
        new_neurons = {s, t} - kept_neurons
        if len(kept_neurons) + len(new_neurons) <= pos_budget:
            kept_neurons.update(new_neurons)
            pos_keep_idx.append(i)

    for i in range(len(neg_src)):
        s, t = int(neg_src[i]), int(neg_tgt[i])
        new_neurons = {s, t} - kept_neurons
        if len(kept_neurons) + len(new_neurons) <= total_budget:
            kept_neurons.update(new_neurons)
            neg_keep_idx.append(i)

    pos_idx = (
        torch.tensor(pos_keep_idx, dtype=torch.long, device=device)
        if pos_keep_idx else torch.zeros(0, dtype=torch.long, device=device)
    )
    neg_idx = (
        torch.tensor(neg_keep_idx, dtype=torch.long, device=device)
        if neg_keep_idx else torch.zeros(0, dtype=torch.long, device=device)
    )
    pos_src = pos_src[pos_idx]
    pos_tgt = pos_tgt[pos_idx]
    neg_src = neg_src[neg_idx]
    neg_tgt = neg_tgt[neg_idx]
    if syn_counts is not None:
        syn_counts = syn_counts[pos_idx]

    subset_idx = torch.tensor(
        sorted(kept_neurons), dtype=torch.long, device=device,
    )
    return pos_src, pos_tgt, neg_src, neg_tgt, syn_counts, subset_idx
