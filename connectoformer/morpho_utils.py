"""Morphology utilities (FPS subsampling).

Pure-numpy implementation.
"""

import numpy as np


def farthest_point_sample(positions: np.ndarray, k: int) -> np.ndarray:
    """Farthest Point Sampling: select k points that maximize spatial coverage.

    Iteratively picks the point farthest from the already-selected set.
    O(N * k) per call.

    Args:
        positions: (N, 3) array of 3D positions.
        k: number of points to select.

    Returns:
        (k, 3) array of selected positions. If N < k, returns all N
        positions padded with zeros.
    """
    N = positions.shape[0]
    if N == 0:
        return np.zeros((k, 3), dtype=positions.dtype)
    if N <= k:
        pad = np.zeros((k - N, 3), dtype=positions.dtype)
        return np.concatenate([positions, pad], axis=0)

    # Start from the point closest to the centroid (stable across runs).
    centroid = positions.mean(axis=0)
    dists_to_centroid = ((positions - centroid) ** 2).sum(axis=1)
    first_idx = int(np.argmin(dists_to_centroid))

    selected = np.empty((k, 3), dtype=positions.dtype)
    selected[0] = positions[first_idx]

    # min_dist[i] = min distance from positions[i] to any selected point.
    min_dist = ((positions - selected[0]) ** 2).sum(axis=1)

    for j in range(1, k):
        farthest = int(np.argmax(min_dist))
        selected[j] = positions[farthest]
        dist_to_new = ((positions - selected[j]) ** 2).sum(axis=1)
        np.minimum(min_dist, dist_to_new, out=min_dist)

    return selected

