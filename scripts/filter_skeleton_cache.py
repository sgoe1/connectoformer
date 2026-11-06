"""Filter skeleton target caches to match the data pipeline neuron set.

The cache may have been built with all neurons from coordinates (139,255)
but the data pipeline uses the intersection of coordinates & connections
(138,584). This script re-indexes the cache in-place.

Usage (on HPC):
    python scripts/filter_skeleton_cache.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from connectoformer.loaders import load_neuron_coordinates, load_connections

FLYWIRE_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "flywire_data")


def main():
    # 1. Compute the two neuron ID lists.
    coord_df = load_neuron_coordinates()
    conn_df = load_connections(use_threshold=True)

    all_ids = sorted(coord_df.index)  # what cache was built with
    conn_rids = set(conn_df["pre_root_id"]) | set(conn_df["post_root_id"])
    filtered_ids = sorted(set(coord_df.index) & conn_rids)  # what pipeline uses

    print(f"All coordinates: {len(all_ids):,}")
    print(f"Filtered (coords & connections): {len(filtered_ids):,}")

    if len(all_ids) == len(filtered_ids):
        print("Counts match — no filtering needed.")
        return

    # 2. Build index mapping: filtered position → all position.
    all_id_to_idx = {rid: i for i, rid in enumerate(all_ids)}
    keep_idx = torch.tensor([all_id_to_idx[rid] for rid in filtered_ids])

    # 3. Filter each cache file.
    for k in [64, 128]:
        path = os.path.join(FLYWIRE_DATA_DIR, f"skeleton_targets_K{k}_R128.pt")
        if not os.path.exists(path):
            print(f"K={k}: {path} not found, skipping")
            continue

        data = torch.load(path, map_location="cpu", weights_only=False)
        old_M = data["target_positions"].shape[0]

        if old_M == len(filtered_ids):
            print(f"K={k}: already correct size ({old_M:,}), skipping")
            continue

        if old_M != len(all_ids):
            print(f"K={k}: unexpected M={old_M:,} (expected {len(all_ids):,} or "
                  f"{len(filtered_ids):,}), skipping")
            continue

        filtered = {
            "target_positions": data["target_positions"][keep_idx],
            "target_mask": data["target_mask"][keep_idx],
        }
        torch.save(filtered, path)
        n_valid = int(filtered["target_mask"].any(dim=1).sum())
        print(f"K={k}: {old_M:,} → {filtered['target_positions'].shape[0]:,}, "
              f"{n_valid:,} neurons with valid targets")

    print("Done.")


if __name__ == "__main__":
    main()
