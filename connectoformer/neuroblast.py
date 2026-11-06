"""Neuroblast (hemilineage + neuropil) group assignment.

Builds per-neuron NB-group ids from FlyWire's classification.csv +
neurons.csv.
"""

import numpy as np
import pandas as pd
import torch


def _build_neuroblast_assignments(
    neuron_ids: list,
    classification_df: pd.DataFrame,
    neurons_df: pd.DataFrame,
    min_group_size: int = 50,
) -> tuple:
    """Assign neurons to hemilineage-based neuroblast groups.

    Reuses the grouping logic from seeding.py:
    1. Neurons with a hemilineage in classification.csv get their hemilineage group.
    2. Remaining neurons get grouped by neuropil region from neurons.csv
       (only groups with >= min_group_size neurons).
    3. Neurons that don't fit any group get an "ungrouped" catch-all.

    Args:
        neuron_ids: ordered list of root_ids.
        classification_df: DataFrame from classification.csv.
        neurons_df: DataFrame from neurons.csv.
        min_group_size: minimum neurons for a neuropil group.

    Returns:
        (neuroblast_ids, n_neuroblasts, group_names):
            neuroblast_ids: (M,) long tensor.
            n_neuroblasts: int.
            group_names: list of group name strings.
    """
    rid_set = set(neuron_ids)
    rid_to_idx = {rid: i for i, rid in enumerate(neuron_ids)}
    M = len(neuron_ids)

    # Result: neuroblast_id per neuron, -1 = unassigned.
    nb_assignment = np.full(M, -1, dtype=np.int64)
    group_names = []
    group_id = 0

    # 1. Hemilineage groups from classification.csv.
    hemi_df = classification_df.dropna(subset=["hemilineage"])
    hemi_df = hemi_df[hemi_df["hemilineage"] != ""]
    if "sub_class" in hemi_df.columns:
        hemi_df = hemi_df[hemi_df["sub_class"] != "putative_primary"]

    hemi_root_ids = set()
    for hemi_name, group in hemi_df.groupby("hemilineage"):
        group_rids = set(group["root_id"]) & rid_set
        if len(group_rids) == 0:
            continue
        for rid in group_rids:
            nb_assignment[rid_to_idx[rid]] = group_id
            hemi_root_ids.add(rid)
        group_names.append(f"hemi:{hemi_name}")
        group_id += 1

    n_hemi = group_id

    # 2. Neuropil groups for neurons WITHOUT hemilineage.
    non_hemi = neurons_df[~neurons_df["root_id"].isin(hemi_root_ids)]
    non_hemi = non_hemi.dropna(subset=["group"])
    non_hemi = non_hemi[non_hemi["group"] != ""]

    for group_name, group in non_hemi.groupby("group"):
        group_rids = set(group["root_id"]) & rid_set
        # Only neurons not already assigned to a hemilineage.
        group_rids = {rid for rid in group_rids if nb_assignment[rid_to_idx[rid]] == -1}
        if len(group_rids) < min_group_size:
            continue
        for rid in group_rids:
            nb_assignment[rid_to_idx[rid]] = group_id
        group_names.append(f"neuropil:{group_name}")
        group_id += 1

    n_neuropil = group_id - n_hemi

    # 3. Catch-all for unassigned neurons.
    n_unassigned = int((nb_assignment == -1).sum())
    if n_unassigned > 0:
        nb_assignment[nb_assignment == -1] = group_id
        group_names.append("ungrouped")
        group_id += 1

    n_neuroblasts = group_id

    print(f"  Neuroblast groups: {n_neuroblasts} "
          f"({n_hemi} hemilineage + {n_neuropil} neuropil"
          f"{f' + 1 ungrouped ({n_unassigned:,})' if n_unassigned > 0 else ''})")

    return torch.tensor(nb_assignment, dtype=torch.long), n_neuroblasts, group_names

