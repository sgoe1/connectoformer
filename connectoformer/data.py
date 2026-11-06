"""SWC skeleton parsing and dataset for Morphology Encoder.

Parses SWC files into tree structures, computes growth-ordered node
features, and builds a PyTorch Dataset for minibatch encoding.
"""

import os
import warnings
from collections import deque
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.utils.data import Dataset

from connectoformer.morpho_utils import farthest_point_sample


# ---------------------------------------------------------------------------
# SWC tree parsing
# ---------------------------------------------------------------------------

def parse_swc_tree(filepath) -> dict:
    """Parse SWC file into a full tree structure.

    Extends parse_swc_positions() to also extract parent indices, enabling
    tree traversal, geodesic distance, and bifurcation detection.

    Args:
        filepath: path to .swc file.

    Returns:
        dict with:
            "positions": (N, 3) float64 array of node positions.
            "parent_ids": (N,) int array of parent SWC IDs (-1 for root).
            "node_ids": (N,) int array of SWC node IDs.
            "types": (N,) int array of SWC type codes.
            "radii": (N,) float64 array of node radii.
        Empty arrays on parse error.
    """
    filepath = Path(filepath)
    positions = []
    parent_ids = []
    node_ids = []
    types = []
    radii = []

    try:
        with open(filepath, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 7:
                    try:
                        nid = int(parts[0])
                        ntype = int(parts[1])
                        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                        r = float(parts[5])
                        pid = int(parts[6])
                        node_ids.append(nid)
                        types.append(ntype)
                        positions.append((x, y, z))
                        radii.append(r)
                        parent_ids.append(pid)
                    except (ValueError, IndexError):
                        continue
    except Exception as e:
        warnings.warn(f"Error parsing {filepath}: {e}")
        return {
            "positions": np.zeros((0, 3), dtype=np.float64),
            "parent_ids": np.array([], dtype=np.int64),
            "node_ids": np.array([], dtype=np.int64),
            "types": np.array([], dtype=np.int64),
            "radii": np.array([], dtype=np.float64),
        }

    if not positions:
        return {
            "positions": np.zeros((0, 3), dtype=np.float64),
            "parent_ids": np.array([], dtype=np.int64),
            "node_ids": np.array([], dtype=np.int64),
            "types": np.array([], dtype=np.int64),
            "radii": np.array([], dtype=np.float64),
        }

    return {
        "positions": np.array(positions, dtype=np.float64),
        "parent_ids": np.array(parent_ids, dtype=np.int64),
        "node_ids": np.array(node_ids, dtype=np.int64),
        "types": np.array(types, dtype=np.int64),
        "radii": np.array(radii, dtype=np.float64),
    }


def _compute_tree_features(tree: dict) -> dict:
    """Compute per-node tree features from parsed SWC.

    Returns:
        dict with:
            "geodesic_dist": (N,) cumulative edge length from root.
            "depth": (N,) topological depth from root.
            "is_bifurcation": (N,) bool, True if node has 2+ children.
            "curvature": (N,) local curvature [0, 1].
            "children": dict mapping node_id -> list of child indices.
            "root_idx": index of root node.
    """
    positions = tree["positions"]
    parent_ids = tree["parent_ids"]
    node_ids = tree["node_ids"]
    N = len(positions)

    if N == 0:
        return {
            "geodesic_dist": np.zeros(0),
            "depth": np.zeros(0, dtype=np.int64),
            "is_bifurcation": np.zeros(0, dtype=bool),
            "curvature": np.zeros(0),
            "parent_idx": np.array([], dtype=np.int64),
            "children": {},
            "root_idx": -1,
        }

    # Build node_id -> index mapping.
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}

    # Find root (parent_id == -1 or parent_id not in node_ids).
    root_idx = -1
    for i, pid in enumerate(parent_ids):
        if pid == -1 or pid not in id_to_idx:
            root_idx = i
            break
    if root_idx == -1:
        root_idx = 0  # fallback

    # Build children map (index -> list of child indices).
    children = {i: [] for i in range(N)}
    parent_idx = np.full(N, -1, dtype=np.int64)
    for i, pid in enumerate(parent_ids):
        if pid in id_to_idx and id_to_idx[pid] != i:
            pi = id_to_idx[pid]
            children[pi].append(i)
            parent_idx[i] = pi

    # BFS from root to compute geodesic distance and depth.
    geodesic_dist = np.zeros(N, dtype=np.float64)
    depth = np.zeros(N, dtype=np.int64)
    visited = np.zeros(N, dtype=bool)

    queue = deque([root_idx])
    visited[root_idx] = True

    while queue:
        node = queue.popleft()
        for child in children[node]:
            if not visited[child]:
                visited[child] = True
                edge_len = np.linalg.norm(positions[child] - positions[node])
                geodesic_dist[child] = geodesic_dist[node] + edge_len
                depth[child] = depth[node] + 1
                queue.append(child)

    # Handle disconnected nodes (shouldn't happen in valid SWC).
    for i in range(N):
        if not visited[i]:
            geodesic_dist[i] = 0.0
            depth[i] = 0

    # Bifurcation: 2+ children.
    is_bifurcation = np.array([len(children[i]) >= 2 for i in range(N)])

    # Local curvature: angle between incoming and outgoing edge.
    curvature = np.zeros(N, dtype=np.float64)
    for i in range(N):
        pi = parent_idx[i]
        if pi == -1 or len(children[i]) == 0:
            continue
        # Incoming edge direction.
        incoming = positions[i] - positions[pi]
        in_norm = np.linalg.norm(incoming)
        if in_norm < 1e-10:
            continue
        incoming = incoming / in_norm
        # Average outgoing edge direction.
        outgoing_sum = np.zeros(3)
        n_children = 0
        for ci in children[i]:
            out = positions[ci] - positions[i]
            out_norm = np.linalg.norm(out)
            if out_norm > 1e-10:
                outgoing_sum += out / out_norm
                n_children += 1
        if n_children == 0:
            continue
        outgoing = outgoing_sum / n_children
        out_norm = np.linalg.norm(outgoing)
        if out_norm < 1e-10:
            continue
        outgoing = outgoing / out_norm
        # Curvature = 1 - cos(angle), in [0, 2] -> normalize to [0, 1].
        cos_angle = np.clip(np.dot(incoming, outgoing), -1, 1)
        curvature[i] = (1.0 - cos_angle) / 2.0

    # Subtree size: number of descendants (including self).
    subtree_size = np.ones(N, dtype=np.float64)
    # Process in reverse BFS order (leaves first).
    bfs_order = []
    bfs_queue = deque([root_idx])
    bfs_visited = set()
    bfs_visited.add(root_idx)
    while bfs_queue:
        node = bfs_queue.popleft()
        bfs_order.append(node)
        for child in children[node]:
            if child not in bfs_visited:
                bfs_visited.add(child)
                bfs_queue.append(child)
    for node in reversed(bfs_order):
        for child in children[node]:
            subtree_size[node] += subtree_size[child]

    # Branch index: assign each node to a branch (0 = trunk, increments at forks).
    branch_index = np.zeros(N, dtype=np.float64)
    next_branch_id = 1
    for node in bfs_order:
        if len(children[node]) >= 2:
            # At a fork, assign new branch IDs to children (sorted by subtree
            # size so largest subtree keeps parent branch).
            sorted_children = sorted(children[node],
                                     key=lambda c: subtree_size[c], reverse=True)
            # First child inherits parent branch.
            branch_index[sorted_children[0]] = branch_index[node]
            # Remaining children get new branches.
            for ci in sorted_children[1:]:
                branch_index[ci] = next_branch_id
                next_branch_id += 1
        elif len(children[node]) == 1:
            branch_index[children[node][0]] = branch_index[node]

    return {
        "geodesic_dist": geodesic_dist,
        "depth": depth,
        "is_bifurcation": is_bifurcation,
        "curvature": curvature,
        "subtree_size": subtree_size,
        "branch_index": branch_index,
        "parent_idx": parent_idx,
        "children": children,
        "root_idx": root_idx,
    }


def _build_node_features(tree: dict, tree_feats: dict, k_nodes: int,
                         node_feat_dim: int = 7) -> dict:
    """Build growth-ordered node feature sequence for one neuron.

    1. FPS to select k_nodes spatially diverse nodes.
    2. Re-sort by geodesic distance (growth order).
    3. Compute per-node features (7D base, 10D extended, or 15D invariant).

    Features:
        0-2: relative position (soma-centered, extent-normalized)
        3:   geodesic distance (normalized [0,1])
        4:   tree depth (normalized [0,1])
        5:   is_bifurcation (0 or 1)
        6:   local curvature ([0,1])
        --- extended (node_feat_dim=10) ---
        7:   log radius (log1p-normalized)
        8:   branch index (normalized [0,1])
        9:   subtree size (log-normalized)
        --- SE(3)-invariant (node_feat_dim=15) ---
        10:  parent edge length (normalized [0,1])
        11:  branch angle (normalized [0,1])
        12:  child angle ratio ([0,1])
        13:  torsion (normalized [0,1])
        14:  sibling count (normalized [0,1])

    Args:
        tree: output of parse_swc_tree().
        tree_feats: output of _compute_tree_features().
        k_nodes: number of nodes to select.
        node_feat_dim: 7 for base features, 10 for extended, 15 for invariant.

    Returns:
        dict with:
            "features": (k_nodes, node_feat_dim) float32 — per-node features.
            "mask": (k_nodes,) bool — True for valid nodes.
            "cable_length": float — total skeleton edge length.
    """
    positions = tree["positions"]
    N = len(positions)

    if N == 0:
        result = {
            "features": np.zeros((k_nodes, node_feat_dim), dtype=np.float32),
            "mask": np.zeros(k_nodes, dtype=bool),
            "cable_length": 0.0,
        }
        return result

    # FPS to select k_nodes spatially diverse nodes.
    fps_pts = farthest_point_sample(positions.astype(np.float32), k_nodes)

    # Find which original nodes are closest to FPS points.
    # (FPS returns positions, we need indices for feature lookup.)
    if N <= k_nodes:
        selected_idx = np.arange(N)
        n_valid = N
    else:
        # Match FPS points back to original indices via nearest neighbor.
        from scipy.spatial import cKDTree
        tree_kd = cKDTree(positions)
        _, selected_idx = tree_kd.query(fps_pts, k=1)
        # Deduplicate (FPS shouldn't produce dupes but be safe).
        selected_idx = np.unique(selected_idx)
        n_valid = len(selected_idx)

    # Re-sort selected nodes by geodesic distance (growth order).
    geodesic = tree_feats["geodesic_dist"]
    sort_order = np.argsort(geodesic[selected_idx])
    selected_idx = selected_idx[sort_order]

    # Soma position = root node position.
    root_idx = tree_feats["root_idx"]
    soma_pos = positions[root_idx] if root_idx >= 0 else positions[0]

    # Spatial extent for normalization.
    extent = positions.max(axis=0) - positions.min(axis=0)
    extent = np.maximum(extent, 1e-6)  # avoid division by zero

    # Normalize geodesic and depth.
    max_geodesic = geodesic.max() if geodesic.max() > 0 else 1.0
    max_depth = tree_feats["depth"].max() if tree_feats["depth"].max() > 0 else 1

    # Pre-compute all edge lengths (needed for cable_length and SE(3) features).
    parent_idx = tree_feats["parent_idx"]
    children = tree_feats["children"]
    edge_lengths = np.zeros(N, dtype=np.float64)
    for i in range(N):
        pi = parent_idx[i]
        if pi >= 0:
            edge_lengths[i] = np.linalg.norm(positions[i] - positions[pi])

    # Total cable length (sum of all edge lengths).
    cable_length = float(edge_lengths.sum()) if N > 1 else 0.0

    # Build feature array.
    features = np.zeros((k_nodes, node_feat_dim), dtype=np.float32)
    mask = np.zeros(k_nodes, dtype=bool)

    # Pre-compute extended feature normalization.
    if node_feat_dim >= 10:
        radii = tree.get("radii", np.ones(N))
        max_log_radius = np.log1p(radii.max()) if radii.max() > 0 else 1.0
        branch_idx = tree_feats["branch_index"]
        max_branch = branch_idx.max() if branch_idx.max() > 0 else 1.0
        sub_size = tree_feats["subtree_size"]
        max_log_sub = np.log1p(sub_size.max()) if sub_size.max() > 1 else 1.0

    # Pre-compute SE(3)-invariant features (dims 10-14).
    if node_feat_dim >= 15:
        max_edge_len = edge_lengths.max() if edge_lengths.max() > 0 else 1.0

    for j, orig_idx in enumerate(selected_idx):
        if j >= k_nodes:
            break
        # 1. Relative position (3D): (node - soma) / extent, ~[-1, 1].
        features[j, 0:3] = (positions[orig_idx] - soma_pos) / extent
        # 2. Geodesic distance normalized (1D): [0, 1].
        features[j, 3] = geodesic[orig_idx] / max_geodesic
        # 3. Depth normalized (1D): [0, 1].
        features[j, 4] = tree_feats["depth"][orig_idx] / max_depth
        # 4. Is bifurcation (1D): 0 or 1.
        features[j, 5] = float(tree_feats["is_bifurcation"][orig_idx])
        # 5. Local curvature (1D): [0, 1].
        features[j, 6] = tree_feats["curvature"][orig_idx]
        # Extended features (node_feat_dim=10).
        if node_feat_dim >= 10:
            # 6. Log radius, normalized [0, 1].
            features[j, 7] = np.log1p(radii[orig_idx]) / max_log_radius
            # 7. Branch index, normalized [0, 1].
            features[j, 8] = branch_idx[orig_idx] / max_branch
            # 8. Subtree size, log-normalized [0, 1].
            features[j, 9] = np.log1p(sub_size[orig_idx]) / max_log_sub
        # SE(3)-invariant features (node_feat_dim=15).
        if node_feat_dim >= 15:
            i = orig_idx
            pi = parent_idx[i]
            # 10. Parent edge length, normalized [0, 1].
            features[j, 10] = edge_lengths[i] / max_edge_len
            # 11. Branch angle: angle between incoming and mean outgoing edge.
            if pi >= 0 and len(children[i]) > 0:
                incoming = positions[i] - positions[pi]
                in_norm = np.linalg.norm(incoming)
                outgoing_sum = np.zeros(3)
                n_ch = 0
                for ci in children[i]:
                    out = positions[ci] - positions[i]
                    out_n = np.linalg.norm(out)
                    if out_n > 1e-10:
                        outgoing_sum += out / out_n
                        n_ch += 1
                if in_norm > 1e-10 and n_ch > 0:
                    outgoing = outgoing_sum / n_ch
                    out_n2 = np.linalg.norm(outgoing)
                    if out_n2 > 1e-10:
                        cos_a = np.clip(np.dot(incoming / in_norm, outgoing / out_n2), -1, 1)
                        features[j, 11] = np.arccos(cos_a) / np.pi
            # 12. Child angle ratio: min/max child angles at bifurcations.
            if len(children[i]) >= 2:
                incoming = positions[i] - positions[pi] if pi >= 0 else np.zeros(3)
                in_norm = np.linalg.norm(incoming)
                if in_norm > 1e-10:
                    in_dir = incoming / in_norm
                    child_angles = []
                    for ci in children[i]:
                        out = positions[ci] - positions[i]
                        out_n = np.linalg.norm(out)
                        if out_n > 1e-10:
                            cos_a = np.clip(np.dot(in_dir, out / out_n), -1, 1)
                            child_angles.append(np.arccos(cos_a))
                    if len(child_angles) >= 2:
                        features[j, 12] = min(child_angles) / max(max(child_angles), 1e-10)
            # 13. Torsion: dihedral angle (grandparent, parent, node, child).
            gp = parent_idx[pi] if pi >= 0 else -1
            if gp >= 0 and pi >= 0 and len(children[i]) > 0:
                v1 = positions[pi] - positions[gp]
                v2 = positions[i] - positions[pi]
                # Use first child for torsion.
                ci = children[i][0]
                v3 = positions[ci] - positions[i]
                n1 = np.cross(v1, v2)
                n2 = np.cross(v2, v3)
                n1_norm = np.linalg.norm(n1)
                n2_norm = np.linalg.norm(n2)
                if n1_norm > 1e-10 and n2_norm > 1e-10:
                    cos_t = np.clip(np.dot(n1 / n1_norm, n2 / n2_norm), -1, 1)
                    features[j, 13] = np.arccos(cos_t) / np.pi
            # 14. Sibling count: parent's child count - 1, capped at 4, /4.
            if pi >= 0:
                n_siblings = len(children[pi]) - 1
                features[j, 14] = min(n_siblings, 4) / 4.0
        mask[j] = True

    result = {
        "features": features,
        "mask": mask,
        "cable_length": cable_length,
    }

    return result


# ---------------------------------------------------------------------------
# Branch-segment tokenization (Phase 3)
# ---------------------------------------------------------------------------

def _decompose_segments(tree: dict, tree_feats: dict) -> list:
    """Decompose an SWC tree into branch segments.

    A segment is a maximal non-branching path: starts at root/bifurcation,
    ends at leaf/bifurcation.

    Args:
        tree: output of parse_swc_tree().
        tree_feats: output of _compute_tree_features() (must include
            parent_idx and children).

    Returns:
        List of dicts, each with:
            "node_indices": list of node indices in this segment (ordered root→tip).
            "parent_segment": index of parent segment (-1 for root segment).
            "child_segments": list of child segment indices.
            "depth": segment depth from root segment.
            "child_rank": which child of parent (0-based, -1 for root).
    """
    positions = tree["positions"]
    N = len(positions)
    if N == 0:
        return []

    parent_idx = tree_feats["parent_idx"]
    children = tree_feats["children"]
    root_idx = tree_feats["root_idx"]

    segments = []
    node_to_segment = np.full(N, -1, dtype=np.int64)

    def _trace_segment(start_node, parent_seg_idx, child_rank):
        """Trace a segment from start_node until a bifurcation or leaf."""
        seg_idx = len(segments)
        seg_nodes = [start_node]
        node = start_node

        # Walk until bifurcation (>1 child) or leaf (0 children).
        while len(children[node]) == 1:
            node = children[node][0]
            seg_nodes.append(node)

        for n in seg_nodes:
            node_to_segment[n] = seg_idx

        segments.append({
            "node_indices": seg_nodes,
            "parent_segment": parent_seg_idx,
            "child_segments": [],
            "depth": 0 if parent_seg_idx < 0 else segments[parent_seg_idx]["depth"] + 1,
            "child_rank": child_rank,
        })

        if parent_seg_idx >= 0:
            segments[parent_seg_idx]["child_segments"].append(seg_idx)

        # Recurse into children at the terminal bifurcation.
        terminal = seg_nodes[-1]
        if len(children[terminal]) >= 2:
            # Sort children by subtree size (largest first).
            subtree_size = tree_feats["subtree_size"]
            sorted_ch = sorted(children[terminal],
                               key=lambda c: subtree_size[c], reverse=True)
            for rank, ch in enumerate(sorted_ch):
                _trace_segment(ch, seg_idx, rank)

    _trace_segment(root_idx, -1, -1)
    return segments


def _compute_strahler_order(segments: list) -> np.ndarray:
    """Compute Strahler order for each segment.

    Returns:
        (n_segments,) int array of Strahler orders.
    """
    n_seg = len(segments)
    strahler = np.zeros(n_seg, dtype=np.int64)

    # Process in reverse BFS order (leaves first).
    # Build BFS order.
    bfs = []
    queue = deque([0])  # root segment
    while queue:
        s = queue.popleft()
        bfs.append(s)
        for c in segments[s]["child_segments"]:
            queue.append(c)

    for s in reversed(bfs):
        ch_orders = [strahler[c] for c in segments[s]["child_segments"]]
        if not ch_orders:
            strahler[s] = 1
        else:
            max_order = max(ch_orders)
            count_max = ch_orders.count(max_order)
            strahler[s] = max_order + 1 if count_max >= 2 else max_order

    return strahler


def _dfs_order_selected(segments, selected_idx):
    """DFS-order a subset of segments, preserving parent-before-child.

    Traverses the full segment tree in DFS order but only emits segments
    that are in the selected set. Non-selected segments are visited to
    reach selected descendants. Also builds parent_token_idx (the token
    position of each segment's nearest selected ancestor).

    Args:
        segments: list of segment dicts from _decompose_segments().
        selected_idx: 1-D int array of segment indices to keep.

    Returns:
        ordered_idx: (n_selected,) int64 — segment indices in DFS order.
        parent_token_idx: (n_selected,) int64 — token pos of nearest
            selected ancestor (-1 for root).
    """
    selected_set = set(int(s) for s in selected_idx)
    ordered = []
    parent_tokens = []

    # Stack: (segment_index, nearest_selected_ancestor_token_pos)
    stack = [(0, -1)]
    while stack:
        seg_idx, ancestor_token = stack.pop()

        current_ancestor = ancestor_token
        if seg_idx in selected_set:
            token_pos = len(ordered)
            ordered.append(seg_idx)
            parent_tokens.append(ancestor_token)
            current_ancestor = token_pos

        # Push children in reverse so first child (largest subtree) is popped first.
        for ch in reversed(segments[seg_idx]["child_segments"]):
            stack.append((ch, current_ancestor))

    return np.array(ordered, dtype=np.int64), np.array(parent_tokens, dtype=np.int64)


def _bfs_order_selected(segments, selected_idx):
    """BFS-order a subset of segments, preserving parent-before-child.

    Same contract as _dfs_order_selected but uses FIFO queue (breadth-first).
    In BFS, all shallower segments appear before deeper ones, and siblings
    are adjacent in the output sequence.

    Args:
        segments: list of segment dicts from _decompose_segments().
        selected_idx: 1-D int array of segment indices to keep.

    Returns:
        ordered_idx: (n_selected,) int64 — segment indices in BFS order.
        parent_token_idx: (n_selected,) int64 — token pos of nearest
            selected ancestor (-1 for root).
    """
    selected_set = set(int(s) for s in selected_idx)
    ordered = []
    parent_tokens = []

    # Queue: (segment_index, nearest_selected_ancestor_token_pos)
    queue = deque([(0, -1)])
    while queue:
        seg_idx, ancestor_token = queue.popleft()

        current_ancestor = ancestor_token
        if seg_idx in selected_set:
            token_pos = len(ordered)
            ordered.append(seg_idx)
            parent_tokens.append(ancestor_token)
            current_ancestor = token_pos

        # Enqueue children in natural order (rank 0 first).
        for ch in segments[seg_idx]["child_segments"]:
            queue.append((ch, current_ancestor))

    return np.array(ordered, dtype=np.int64), np.array(parent_tokens, dtype=np.int64)


def _build_branch_segments(tree: dict, tree_feats: dict, k_branches: int,
                           branch_feat_dim: int = 15,
                           max_segments: int = None,
                           hierarchical_summary_tokens: int = 0,
                           traversal_order: str = "dfs",
                           truncation_policy: str = "fps") -> dict:
    """Build branch-segment feature sequence for one neuron.

    Decomposes the SWC tree into segments, computes per-segment features,
    and subsamples to k_branches via FPS on segment midpoints.

    Per-segment features (15D):
        0-2: direction (unit vector start→end, in parent segment's local frame)
        3:   length (normalized by max segment length)
        4:   path length / cable length
        5:   tortuosity (path_length/euclidean_length - 1, capped at 5, /5)
        6:   mean radius (log1p-normalized)
        7:   node count (log1p-normalized)
        8:   segment depth (normalized)
        9:   Strahler order (normalized)
        10:  subtree cable length (normalized)
        11:  torsion relative to parent segment
        12:  branch angle relative to parent
        13:  sibling angle (0 if no sibling)
        14:  is terminal (0 or 1)

    Args:
        tree: output of parse_swc_tree().
        tree_feats: output of _compute_tree_features().
        k_branches: max segments to keep (output padding size).
        branch_feat_dim: feature dimensions per segment (15).
        max_segments: if set, use variable-length mode — skip FPS when
            n_seg <= max_segments, else FPS to max_segments.  Output arrays
            are sized to actual n_valid (not padded to k_branches).

    Returns:
        dict with:
            "features": (k_branches, branch_feat_dim) float32.
            "mask": (k_branches,) bool.
            "cable_length": float.
            "path_depths": (k_branches,) int — depth of each segment.
            "path_child_indices": (k_branches,) int — child rank at each level.
    """
    positions = tree["positions"]
    N = len(positions)

    # Output padding size: k_branches for fixed-length, 0 for varlen empty.
    out_size = k_branches
    if max_segments is not None:
        out_size = 0  # varlen: empty result has 0 rows

    empty = {
        "features": np.zeros((out_size, branch_feat_dim), dtype=np.float32),
        "mask": np.zeros(out_size, dtype=bool),
        "cable_length": 0.0,
        "path_depths": np.zeros(out_size, dtype=np.int64),
        "path_child_indices": np.zeros(out_size, dtype=np.int64),
        "parent_token_idx": np.full(out_size, -1, dtype=np.int64),
        "token_type": np.zeros(out_size, dtype=np.int64),
        "summary_anchor_segment_idx": np.full(out_size, -1, dtype=np.int64),
        "summary_level": np.zeros(out_size, dtype=np.int64),
        # was_truncated[i] = True if segment i was kept but had at least
        # one original child that did NOT make it into the kept set.
        # Always populated regardless of truncation_policy.
        "was_truncated": np.zeros(out_size, dtype=bool),
    }

    if N < 2:
        return empty

    # Soma position and bounding-box extent for absolute position dims 15-17.
    root_idx = tree_feats.get("root_idx", 0)
    _soma_pos = positions[root_idx].copy() if root_idx >= 0 else positions[0].copy()
    _extent = positions.max(axis=0) - positions.min(axis=0)
    _extent = np.maximum(_extent, 1e-6)

    # Decompose into segments.
    segments = _decompose_segments(tree, tree_feats)
    n_seg = len(segments)
    if n_seg == 0:
        return empty

    # Compute Strahler orders.
    strahler = _compute_strahler_order(segments)
    max_strahler = strahler.max() if strahler.max() > 0 else 1

    # Compute per-segment properties.
    radii = tree.get("radii", np.ones(N))
    seg_midpoints = np.zeros((n_seg, 3), dtype=np.float64)
    seg_directions = np.zeros((n_seg, 3), dtype=np.float64)
    seg_lengths = np.zeros(n_seg, dtype=np.float64)
    seg_path_lengths = np.zeros(n_seg, dtype=np.float64)
    seg_mean_radii = np.zeros(n_seg, dtype=np.float64)
    seg_node_counts = np.zeros(n_seg, dtype=np.float64)

    # Subtree cable length: sum of all descendant segment lengths.
    subtree_cable = np.zeros(n_seg, dtype=np.float64)

    for si, seg in enumerate(segments):
        nodes = seg["node_indices"]
        pts = positions[nodes]
        seg_midpoints[si] = pts.mean(axis=0)
        seg_node_counts[si] = len(nodes)
        seg_mean_radii[si] = radii[nodes].mean()

        # Segment direction: start→end.
        direction = pts[-1] - pts[0]
        euclidean_len = np.linalg.norm(direction)
        seg_lengths[si] = euclidean_len
        if euclidean_len > 1e-10:
            seg_directions[si] = direction / euclidean_len

        # Path length (sum of edge lengths within segment).
        path_len = 0.0
        for k in range(1, len(pts)):
            path_len += np.linalg.norm(pts[k] - pts[k-1])
        seg_path_lengths[si] = path_len

    # Total cable length.
    total_cable = seg_path_lengths.sum()
    max_seg_len = seg_lengths.max() if seg_lengths.max() > 0 else 1.0

    # Compute subtree cable lengths (bottom-up).
    bfs_order = []
    queue = deque([0])
    while queue:
        s = queue.popleft()
        bfs_order.append(s)
        for c in segments[s]["child_segments"]:
            queue.append(c)
    for s in reversed(bfs_order):
        subtree_cable[s] = seg_path_lengths[s]
        for c in segments[s]["child_segments"]:
            subtree_cable[s] += subtree_cable[c]
    max_subtree_cable = subtree_cable.max() if subtree_cable.max() > 0 else 1.0

    max_depth = max(seg["depth"] for seg in segments) if segments else 1
    max_depth = max(max_depth, 1)
    max_log_radius = np.log1p(seg_mean_radii.max()) if seg_mean_radii.max() > 0 else 1.0
    max_log_nodes = np.log1p(seg_node_counts.max()) if seg_node_counts.max() > 1 else 1.0

    seg_props = {
        "seg_midpoints": seg_midpoints,
        "seg_directions": seg_directions,
        "seg_lengths": seg_lengths,
        "seg_path_lengths": seg_path_lengths,
        "seg_mean_radii": seg_mean_radii,
        "seg_node_counts": seg_node_counts,
        "subtree_cable": subtree_cable,
        "strahler": strahler,
        "total_cable": total_cable,
        "max_seg_len": max_seg_len,
        "max_subtree_cable": max_subtree_cable,
        "max_depth": max_depth,
        "max_strahler": max_strahler,
        "max_log_radius": max_log_radius,
        "max_log_nodes": max_log_nodes,
        "soma_pos": _soma_pos,
        "extent": _extent,
    }
    segment_features = np.stack(
        [_compute_segment_feature_vector(si, segments, seg_props, branch_feat_dim)
         for si in range(n_seg)],
        axis=0,
    ).astype(np.float32)

    total_capacity = max_segments if max_segments is not None else k_branches
    reserved_summary = max(0, int(hierarchical_summary_tokens))
    fps_target = max(1, total_capacity - reserved_summary)

    if n_seg <= fps_target:
        selected_idx = np.arange(n_seg)
    elif truncation_policy == "dfs_from_root":
        # Keep the first fps_target segments in DFS order from the root.
        # _decompose_segments already produces segments in DFS-from-root
        # order (see the recursive _trace_segment in this file), so the
        # first fps_target indices ARE the DFS-from-root prefix.
        # This preserves a coherent proximal subtree at the cost of
        # losing distal terminations on large neurons.
        selected_idx = np.arange(fps_target)
    elif truncation_policy == "fps":
        fps_pts = farthest_point_sample(seg_midpoints.astype(np.float32), fps_target)
        from scipy.spatial import cKDTree
        tree_kd = cKDTree(seg_midpoints)
        _, selected_idx = tree_kd.query(fps_pts, k=1)
        selected_idx = np.unique(selected_idx)
    else:
        raise ValueError(
            f"Unknown truncation_policy: {truncation_policy!r}; "
            f"expected 'fps' or 'dfs_from_root'."
        )

    # Compute was_truncated[s] for every kept segment s: True iff at least
    # one of its original children fell outside the kept set. Both
    # truncation policies use this signal (FPS distal-frontier segments
    # have it; DFS-from-root has it on the leaves of the kept proximal
    # subtree). Computed BEFORE the BFS/DFS-order rewrite so we operate
    # on the original segment index space.
    selected_set = set(int(i) for i in selected_idx.tolist())
    was_truncated_per_seg = np.zeros(n_seg, dtype=bool)
    for si in selected_idx:
        for c in segments[int(si)]["child_segments"]:
            if c not in selected_set:
                was_truncated_per_seg[int(si)] = True
                break

    if traversal_order == "bfs":
        selected_idx, parent_token_idx_arr = _bfs_order_selected(segments, selected_idx)
    else:
        selected_idx, parent_token_idx_arr = _dfs_order_selected(segments, selected_idx)

    summary_anchors = _select_summary_anchor_segments(
        selected_idx,
        segments,
        subtree_cable,
        reserved_summary,
        total_capacity,
    )
    summary_by_anchor = {}
    for anchor_si in summary_anchors:
        desc = _collect_descendant_segments(segments, anchor_si)
        weights = seg_path_lengths[desc].astype(np.float64)
        if (not np.isfinite(weights).all()) or float(weights.sum()) <= 0:
            weights = np.ones(len(desc), dtype=np.float64)
        summary_feat = np.average(
            segment_features[desc], axis=0, weights=weights,
        ).astype(np.float32)
        summary_by_anchor.setdefault(int(anchor_si), []).append(summary_feat)

    n_base = len(selected_idx)
    n_summary = sum(len(v) for v in summary_by_anchor.values())
    feat_size = k_branches if max_segments is None else min(total_capacity, n_base + n_summary)
    features = np.zeros((feat_size, branch_feat_dim), dtype=np.float32)
    mask = np.zeros(feat_size, dtype=bool)
    path_depths = np.zeros(feat_size, dtype=np.int64)
    path_child_indices = np.zeros(feat_size, dtype=np.int64)
    parent_token_idx_padded = np.full(feat_size, -1, dtype=np.int64)
    token_type = np.zeros(feat_size, dtype=np.int64)
    summary_anchor_segment_idx = np.full(feat_size, -1, dtype=np.int64)
    summary_level = np.zeros(feat_size, dtype=np.int64)

    was_truncated_padded = np.zeros(feat_size, dtype=bool)

    base_old_to_new = {}
    cursor = 0
    for old_pos, si in enumerate(selected_idx):
        if cursor >= feat_size:
            break
        parent_old = int(parent_token_idx_arr[old_pos])
        parent_new = base_old_to_new[parent_old] if parent_old >= 0 else -1
        features[cursor] = segment_features[si]
        path_depths[cursor] = min(int(segments[si]["depth"]), 31)
        path_child_indices[cursor] = min(max(int(segments[si]["child_rank"]), 0), 7)
        parent_token_idx_padded[cursor] = parent_new
        mask[cursor] = True
        token_type[cursor] = 0
        summary_anchor_segment_idx[cursor] = -1
        summary_level[cursor] = 0
        was_truncated_padded[cursor] = bool(was_truncated_per_seg[int(si)])
        base_old_to_new[old_pos] = cursor
        anchor_pos = cursor
        cursor += 1

        for summary_feat in summary_by_anchor.get(int(si), []):
            if cursor >= feat_size:
                break
            features[cursor] = summary_feat
            path_depths[cursor] = min(int(segments[si]["depth"]) + 1, 31)
            path_child_indices[cursor] = 7
            parent_token_idx_padded[cursor] = anchor_pos
            mask[cursor] = True
            token_type[cursor] = 1
            summary_anchor_segment_idx[cursor] = int(si)
            summary_level[cursor] = 1
            cursor += 1

    n_valid = int(mask.sum())

    result = {
        "features": features,
        "mask": mask,
        "cable_length": float(total_cable),
        "path_depths": path_depths,
        "path_child_indices": path_child_indices,
        "parent_token_idx": parent_token_idx_padded,
        "token_type": token_type,
        "summary_anchor_segment_idx": summary_anchor_segment_idx,
        "summary_level": summary_level,
        "was_truncated": was_truncated_padded,
    }

    return result


def _process_neuron_sequence(args):
    """Worker for parallel sequence building.

    Args:
        args: tuple of (root_id, swc_dir, k_nodes, node_feat_dim).
              The legacy 3-tuple form (node_feat_dim=7) is also supported.

    Returns:
        (root_id, features, mask, cable_length, valid)
    """
    if len(args) == 4:
        root_id, swc_dir, k_nodes, node_feat_dim = args
    else:
        root_id, swc_dir, k_nodes = args
        node_feat_dim = 7

    empty_result = (root_id,
                    np.zeros((k_nodes, node_feat_dim), dtype=np.float32),
                    np.zeros(k_nodes, dtype=bool),
                    0.0, False)

    swc_path = Path(swc_dir) / f"{root_id}.swc"
    if not swc_path.exists():
        return empty_result

    tree = parse_swc_tree(swc_path)
    if len(tree["positions"]) == 0:
        return empty_result

    tree_feats = _compute_tree_features(tree)
    node_data = _build_node_features(tree, tree_feats, k_nodes,
                                     node_feat_dim=node_feat_dim)

    return (root_id,
            node_data["features"],
            node_data["mask"],
            node_data["cable_length"],
            True)


def build_growth_ordered_sequences(
    neuron_ids: list,
    swc_dir: str,
    k_nodes: int = 128,
    cache_path: str = None,
    n_workers: int = 4,
    node_feat_dim: int = 7,
) -> dict:
    """Build growth-ordered node feature sequences for all neurons.

    Args:
        neuron_ids: ordered list of root_ids.
        swc_dir: path to SWC directory.
        k_nodes: nodes per neuron.
        cache_path: if set, cache/load as .pt file.
        n_workers: parallel workers (0 = sequential).
        node_feat_dim: 7 for base features, 10 for extended, 15 for invariant.

    Returns:
        dict with:
            "node_features": (M, K, node_feat_dim) float tensor.
            "node_mask": (M, K) bool tensor.
            "cable_lengths": (M,) float tensor.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"  Loading cached sequences from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (cached["node_features"].shape[0] == len(neuron_ids)
                and cached["node_features"].shape[1] == k_nodes
                and cached["node_features"].shape[2] == node_feat_dim):
            return cached
        else:
            print(f"  Cache shape {cached['node_features'].shape} != "
                  f"({len(neuron_ids)}, {k_nodes}, {node_feat_dim}), rebuilding...")

    M = len(neuron_ids)
    swc_dir = str(swc_dir)

    print(f"  Building growth-ordered sequences ({k_nodes} nodes, {node_feat_dim}D) "
          f"for {M:,} neurons...")

    args_list = [(rid, swc_dir, k_nodes, node_feat_dim)
                 for rid in neuron_ids]

    all_features = np.zeros((M, k_nodes, node_feat_dim), dtype=np.float32)
    all_masks = np.zeros((M, k_nodes), dtype=bool)
    all_cable = np.zeros(M, dtype=np.float32)
    n_found = 0

    import time as _time
    _t0 = _time.time()
    _log_interval = max(M // 20, 1000)  # ~5% increments

    if n_workers > 0 and M > 100:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = executor.map(_process_neuron_sequence, args_list, chunksize=256)
            for i, result_tuple in enumerate(results):
                rid, feats, mask, cable, valid = result_tuple
                all_features[i] = feats
                all_masks[i] = mask
                all_cable[i] = cable
                if valid:
                    n_found += 1
                if (i + 1) % _log_interval == 0 or i == M - 1:
                    _elapsed = _time.time() - _t0
                    _rate = (i + 1) / _elapsed if _elapsed > 0 else 0
                    _eta = (M - i - 1) / _rate if _rate > 0 else 0
                    print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                          f"found={n_found:,} "
                          f"[{_elapsed:.0f}s elapsed, ~{_eta:.0f}s remaining]",
                          flush=True)
    else:
        for i, args in enumerate(args_list):
            result_tuple = _process_neuron_sequence(args)
            rid, feats, mask, cable, valid = result_tuple
            all_features[i] = feats
            all_masks[i] = mask
            all_cable[i] = cable
            if valid:
                n_found += 1
            if (i + 1) % _log_interval == 0 or i == M - 1:
                _elapsed = _time.time() - _t0
                print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                      f"found={n_found:,} [{_elapsed:.0f}s elapsed]",
                      flush=True)

    n_missing = M - n_found
    print(f"  Sequences built: {n_found:,} found, {n_missing:,} missing SWC")

    result = {
        "node_features": torch.from_numpy(all_features),
        "node_mask": torch.from_numpy(all_masks),
        "cable_lengths": torch.from_numpy(all_cable),
    }

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(result, cache_path)
        print(f"  Cached to {cache_path}")

    return result


# ---------------------------------------------------------------------------
# Branch-segment sequence building
# ---------------------------------------------------------------------------

def _process_branch_sequence(args):
    """Worker for parallel branch-segment building.

    Args:
        args: (root_id, swc_dir, k_branches, branch_feat_dim,
               traversal_order, hierarchical_summary_tokens, truncation_policy)

    Returns:
        (root_id, features, mask, cable_length, valid, path_depths,
         path_child_indices, parent_token_idx, token_type,
         summary_anchor_segment_idx, summary_level, was_truncated)
    """
    (root_id, swc_dir, k_branches, branch_feat_dim,
     traversal_order, hierarchical_summary_tokens, truncation_policy) = args

    empty = (root_id,
             np.zeros((k_branches, branch_feat_dim), dtype=np.float32),
             np.zeros(k_branches, dtype=bool),
             0.0, False,
             np.zeros(k_branches, dtype=np.int64),
             np.zeros(k_branches, dtype=np.int64),
             np.full(k_branches, -1, dtype=np.int64),
             np.zeros(k_branches, dtype=np.int64),
             np.full(k_branches, -1, dtype=np.int64),
             np.zeros(k_branches, dtype=np.int64),
             np.zeros(k_branches, dtype=bool))  # was_truncated

    swc_path = Path(swc_dir) / f"{root_id}.swc"
    if not swc_path.exists():
        return empty

    tree = parse_swc_tree(swc_path)
    if len(tree["positions"]) < 2:
        return empty

    tree_feats = _compute_tree_features(tree)
    branch_data = _build_branch_segments(tree, tree_feats, k_branches,
                                         branch_feat_dim=branch_feat_dim,
                                         hierarchical_summary_tokens=hierarchical_summary_tokens,
                                         traversal_order=traversal_order,
                                         truncation_policy=truncation_policy)

    return (root_id,
              branch_data["features"],
              branch_data["mask"],
              branch_data["cable_length"],
              True,
              branch_data["path_depths"],
              branch_data["path_child_indices"],
              branch_data["parent_token_idx"],
              branch_data["token_type"],
              branch_data["summary_anchor_segment_idx"],
              branch_data["summary_level"],
              branch_data["was_truncated"])


def build_branch_sequences(
    neuron_ids: list,
    swc_dir: str,
    k_branches: int = 128,
    branch_feat_dim: int = 15,
    cache_path: str = None,
    n_workers: int = 4,
    traversal_order: str = "dfs",
    hierarchical_summary_tokens: int = 0,
    truncation_policy: str = "fps",
) -> dict:
    """Build branch-segment feature sequences for all neurons.

    Args:
        neuron_ids: ordered list of root_ids.
        swc_dir: path to SWC directory.
        k_branches: segments per neuron.
        branch_feat_dim: feature dim per segment.
        cache_path: if set, cache/load as .pt file.
        n_workers: parallel workers.

    Returns:
        dict with:
            "node_features": (M, K, branch_feat_dim) float tensor.
            "node_mask": (M, K) bool tensor.
            "cable_lengths": (M,) float tensor.
            "path_depths": (M, K) long tensor.
            "path_child_indices": (M, K) long tensor.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"  Loading cached branch sequences from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (cached["node_features"].shape[0] == len(neuron_ids)
                and cached["node_features"].shape[1] == k_branches
                and cached["node_features"].shape[2] == branch_feat_dim
                and cached.get("hierarchical_summary_tokens", 0) == hierarchical_summary_tokens):
            if "parent_token_idx" not in cached:
                print(f"  Cache missing parent_token_idx, rebuilding...")
            else:
                return cached
        else:
            print(f"  Cache shape mismatch, rebuilding...")

    M = len(neuron_ids)
    swc_dir = str(swc_dir)

    print(f"  Building branch-segment sequences ({k_branches} segments, "
          f"{branch_feat_dim}D) for {M:,} neurons...")

    args_list = [(rid, swc_dir, k_branches, branch_feat_dim,
                  traversal_order, hierarchical_summary_tokens, truncation_policy)
                 for rid in neuron_ids]

    all_features = np.zeros((M, k_branches, branch_feat_dim), dtype=np.float32)
    all_masks = np.zeros((M, k_branches), dtype=bool)
    all_cable = np.zeros(M, dtype=np.float32)
    all_depths = np.zeros((M, k_branches), dtype=np.int64)
    all_child_idx = np.zeros((M, k_branches), dtype=np.int64)
    all_parent_token_idx = np.full((M, k_branches), -1, dtype=np.int64)
    all_token_type = np.zeros((M, k_branches), dtype=np.int64)
    all_summary_anchor = np.full((M, k_branches), -1, dtype=np.int64)
    all_summary_level = np.zeros((M, k_branches), dtype=np.int64)
    all_was_truncated = np.zeros((M, k_branches), dtype=bool)
    n_found = 0

    import time as _time
    _t0 = _time.time()
    _log_interval = max(M // 20, 1000)

    if n_workers > 0 and M > 100:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = executor.map(_process_branch_sequence, args_list, chunksize=256)
            for i, result_tuple in enumerate(results):
                (rid, feats, mask, cable, valid, depths, cidx, ptidx,
                 ttype, sanchor, slevel, wtrunc) = result_tuple
                all_features[i] = feats
                all_masks[i] = mask
                all_cable[i] = cable
                all_depths[i] = depths
                all_child_idx[i] = cidx
                all_parent_token_idx[i] = ptidx
                all_token_type[i] = ttype
                all_summary_anchor[i] = sanchor
                all_summary_level[i] = slevel
                all_was_truncated[i] = wtrunc
                if valid:
                    n_found += 1
                if (i + 1) % _log_interval == 0 or i == M - 1:
                    _elapsed = _time.time() - _t0
                    _rate = (i + 1) / _elapsed if _elapsed > 0 else 0
                    _eta = (M - i - 1) / _rate if _rate > 0 else 0
                    print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                          f"found={n_found:,} "
                          f"[{_elapsed:.0f}s elapsed, ~{_eta:.0f}s remaining]",
                          flush=True)
    else:
        for i, args in enumerate(args_list):
            result_tuple = _process_branch_sequence(args)
            (rid, feats, mask, cable, valid, depths, cidx, ptidx,
             ttype, sanchor, slevel, wtrunc) = result_tuple
            all_features[i] = feats
            all_masks[i] = mask
            all_cable[i] = cable
            all_depths[i] = depths
            all_child_idx[i] = cidx
            all_parent_token_idx[i] = ptidx
            all_token_type[i] = ttype
            all_summary_anchor[i] = sanchor
            all_summary_level[i] = slevel
            all_was_truncated[i] = wtrunc
            if valid:
                n_found += 1
            if (i + 1) % _log_interval == 0 or i == M - 1:
                _elapsed = _time.time() - _t0
                print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                      f"found={n_found:,} [{_elapsed:.0f}s elapsed]",
                      flush=True)

    n_missing = M - n_found
    print(f"  Branch sequences built: {n_found:,} found, {n_missing:,} missing SWC")

    result = {
        "node_features": torch.from_numpy(all_features),
        "node_mask": torch.from_numpy(all_masks),
        "cable_lengths": torch.from_numpy(all_cable),
        "path_depths": torch.from_numpy(all_depths),
        "path_child_indices": torch.from_numpy(all_child_idx),
        "parent_token_idx": torch.from_numpy(all_parent_token_idx),
        "token_type": torch.from_numpy(all_token_type),
        "summary_anchor_segment_idx": torch.from_numpy(all_summary_anchor),
        "summary_level": torch.from_numpy(all_summary_level),
        "was_truncated": torch.from_numpy(all_was_truncated),
        "truncation_policy": truncation_policy,
        "hierarchical_summary_tokens": int(hierarchical_summary_tokens),
    }

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(result, cache_path)
        print(f"  Cached to {cache_path}")

    return result


# ---------------------------------------------------------------------------
# Variable-length branch-segment sequences
# ---------------------------------------------------------------------------

def _process_branch_sequence_varlen(args):
    """Worker for parallel variable-length branch-segment building.

    Args:
        args: (root_id, swc_dir, max_segments, branch_feat_dim[, traversal_order,
              hierarchical_summary_tokens])

    Returns:
        (root_id, features, cable_length, valid, path_depths,
         path_child_indices, parent_token_idx)
        where features is (L, branch_feat_dim) with L = actual segment count.
    """
    if len(args) >= 6:
        (root_id, swc_dir, max_segments, branch_feat_dim,
         traversal_order, hierarchical_summary_tokens) = args
    elif len(args) >= 5:
        root_id, swc_dir, max_segments, branch_feat_dim, traversal_order = args
        hierarchical_summary_tokens = 0
    else:
        root_id, swc_dir, max_segments, branch_feat_dim = args
        traversal_order = "dfs"
        hierarchical_summary_tokens = 0

    empty = (root_id,
             np.zeros((0, branch_feat_dim), dtype=np.float32),
             0.0, False,
             np.zeros(0, dtype=np.int64),
             np.zeros(0, dtype=np.int64),
             np.full(0, -1, dtype=np.int64),
             np.zeros(0, dtype=np.int64),
             np.full(0, -1, dtype=np.int64),
             np.zeros(0, dtype=np.int64))

    swc_path = Path(swc_dir) / f"{root_id}.swc"
    if not swc_path.exists():
        return empty

    tree = parse_swc_tree(swc_path)
    if len(tree["positions"]) < 2:
        return empty

    tree_feats = _compute_tree_features(tree)
    # k_branches is unused for sizing when max_segments is set.
    branch_data = _build_branch_segments(tree, tree_feats, k_branches=max_segments,
                                         branch_feat_dim=branch_feat_dim,
                                         max_segments=max_segments,
                                         hierarchical_summary_tokens=hierarchical_summary_tokens,
                                         traversal_order=traversal_order)

    return (root_id,
            branch_data["features"],
            branch_data["cable_length"],
            True,
            branch_data["path_depths"],
            branch_data["path_child_indices"],
            branch_data["parent_token_idx"],
            branch_data["token_type"],
            branch_data["summary_anchor_segment_idx"],
            branch_data["summary_level"])


def build_branch_sequences_varlen(
    neuron_ids: list,
    swc_dir: str,
    max_segments: int = 2048,
    branch_feat_dim: int = 15,
    cache_path: str = None,
    n_workers: int = 4,
    traversal_order: str = "dfs",
    hierarchical_summary_tokens: int = 0,
) -> dict:
    """Build variable-length branch-segment sequences for all neurons.

    Unlike build_branch_sequences(), stores per-neuron lists of variable-length
    tensors instead of padding all neurons to the same K. This preserves full
    tree topology for neurons with <= max_segments segments.

    Args:
        neuron_ids: ordered list of root_ids.
        swc_dir: path to SWC directory.
        max_segments: max segments per neuron (FPS applied only when exceeded).
        branch_feat_dim: feature dim per segment.
        cache_path: if set, cache/load as .pt file.
        n_workers: parallel workers.

    Returns:
        dict with:
            "node_features_list": list of M tensors, each (L_i, branch_feat_dim).
            "seq_lengths": (M,) long tensor — actual length per neuron.
            "cable_lengths": (M,) float tensor.
            "path_depths_list": list of M tensors, each (L_i,) long.
            "path_child_indices_list": list of M tensors, each (L_i,) long.
            "parent_token_idx_list": list of M tensors, each (L_i,) long.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"  Loading cached varlen branch sequences from {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (len(cached["node_features_list"]) == len(neuron_ids)
                and cached.get("max_segments") == max_segments
                and cached.get("branch_feat_dim") == branch_feat_dim
                and cached.get("hierarchical_summary_tokens", 0) == hierarchical_summary_tokens):
            return cached
        else:
            print(f"  Cache mismatch, rebuilding...")

    M = len(neuron_ids)
    swc_dir = str(swc_dir)

    print(f"  Building variable-length branch sequences (max={max_segments}, "
          f"{branch_feat_dim}D, H={hierarchical_summary_tokens}) for {M:,} neurons...")

    args_list = [(rid, swc_dir, max_segments, branch_feat_dim, traversal_order,
                  hierarchical_summary_tokens)
                 for rid in neuron_ids]

    node_features_list = []
    cable_lengths = np.zeros(M, dtype=np.float32)
    path_depths_list = []
    path_child_indices_list = []
    parent_token_idx_list = []
    token_type_list = []
    summary_anchor_segment_idx_list = []
    summary_level_list = []
    seq_lengths = np.zeros(M, dtype=np.int64)
    n_found = 0

    import time as _time
    _t0 = _time.time()
    _log_interval = max(M // 20, 1000)

    def _process_result(i, result_tuple):
        nonlocal n_found
        rid, feats, cable, valid, depths, cidx, ptidx, ttype, sanchor, slevel = result_tuple
        node_features_list.append(torch.from_numpy(feats))
        cable_lengths[i] = cable
        path_depths_list.append(torch.from_numpy(depths))
        path_child_indices_list.append(torch.from_numpy(cidx))
        parent_token_idx_list.append(torch.from_numpy(ptidx))
        token_type_list.append(torch.from_numpy(ttype))
        summary_anchor_segment_idx_list.append(torch.from_numpy(sanchor))
        summary_level_list.append(torch.from_numpy(slevel))
        seq_lengths[i] = len(feats)
        if valid:
            n_found += 1

    if n_workers > 0 and M > 100:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = executor.map(_process_branch_sequence_varlen, args_list,
                                   chunksize=256)
            for i, result_tuple in enumerate(results):
                _process_result(i, result_tuple)
                if (i + 1) % _log_interval == 0 or i == M - 1:
                    _elapsed = _time.time() - _t0
                    _rate = (i + 1) / _elapsed if _elapsed > 0 else 0
                    _eta = (M - i - 1) / _rate if _rate > 0 else 0
                    print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                          f"found={n_found:,} "
                          f"[{_elapsed:.0f}s elapsed, ~{_eta:.0f}s remaining]",
                          flush=True)
    else:
        for i, args in enumerate(args_list):
            result_tuple = _process_branch_sequence_varlen(args)
            _process_result(i, result_tuple)
            if (i + 1) % _log_interval == 0 or i == M - 1:
                _elapsed = _time.time() - _t0
                print(f"    {i+1:,}/{M:,} ({100*(i+1)/M:.0f}%) "
                      f"found={n_found:,} [{_elapsed:.0f}s elapsed]",
                      flush=True)

    n_missing = M - n_found
    lengths = seq_lengths[seq_lengths > 0]
    if len(lengths) > 0:
        print(f"  Varlen branch sequences built: {n_found:,} found, "
              f"{n_missing:,} missing SWC")
        print(f"  Lengths: median={np.median(lengths):.0f}, "
              f"mean={np.mean(lengths):.0f}, "
              f"p5={np.percentile(lengths, 5):.0f}, "
              f"p95={np.percentile(lengths, 95):.0f}, "
              f"max={np.max(lengths)}")
    else:
        print(f"  No valid neurons found.")

    result = {
        "node_features_list": node_features_list,
        "seq_lengths": torch.from_numpy(seq_lengths),
        "cable_lengths": torch.from_numpy(cable_lengths),
        "path_depths_list": path_depths_list,
        "path_child_indices_list": path_child_indices_list,
        "parent_token_idx_list": parent_token_idx_list,
        "token_type_list": token_type_list,
        "summary_anchor_segment_idx_list": summary_anchor_segment_idx_list,
        "summary_level_list": summary_level_list,
        "max_segments": max_segments,
        "branch_feat_dim": branch_feat_dim,
        "hierarchical_summary_tokens": int(hierarchical_summary_tokens),
    }

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(result, cache_path)
        _size_mb = os.path.getsize(cache_path) / 1024 / 1024
        print(f"  Cached to {cache_path} ({_size_mb:.0f} MB)")

    return result


# ---------------------------------------------------------------------------
# Shared segment property computation
# ---------------------------------------------------------------------------

def _compute_segment_properties(segments, tree, tree_feats):
    """Compute per-segment geometric and structural properties.

    Factored out from _build_branch_segments so the fixed-K and
    variable-length branch pipelines can share it.

    Args:
        segments: list of segment dicts from _decompose_segments().
        tree: output of parse_swc_tree().
        tree_feats: output of _compute_tree_features().

    Returns:
        dict with:
            seg_midpoints: (n_seg, 3) midpoints.
            seg_directions: (n_seg, 3) unit direction start→end.
            seg_lengths: (n_seg,) euclidean length.
            seg_path_lengths: (n_seg,) path length.
            seg_mean_radii: (n_seg,) mean radius.
            seg_node_counts: (n_seg,) node count.
            subtree_cable: (n_seg,) subtree cable length.
            strahler: (n_seg,) Strahler order.
            total_cable: float.
            max_seg_len: float.
            max_subtree_cable: float.
            max_depth: int.
            max_strahler: int.
            max_log_radius: float.
            max_log_nodes: float.
    """
    positions = tree["positions"]
    N = len(positions)
    n_seg = len(segments)
    radii = tree.get("radii", np.ones(N))

    strahler = _compute_strahler_order(segments)
    max_strahler = max(int(strahler.max()), 1) if n_seg > 0 else 1

    seg_midpoints = np.zeros((n_seg, 3), dtype=np.float64)
    seg_directions = np.zeros((n_seg, 3), dtype=np.float64)
    seg_lengths = np.zeros(n_seg, dtype=np.float64)
    seg_path_lengths = np.zeros(n_seg, dtype=np.float64)
    seg_mean_radii = np.zeros(n_seg, dtype=np.float64)
    seg_node_counts = np.zeros(n_seg, dtype=np.float64)
    subtree_cable = np.zeros(n_seg, dtype=np.float64)

    for si, seg in enumerate(segments):
        nodes = seg["node_indices"]
        pts = positions[nodes]
        seg_midpoints[si] = pts.mean(axis=0)
        seg_node_counts[si] = len(nodes)
        seg_mean_radii[si] = radii[nodes].mean()

        direction = pts[-1] - pts[0]
        euclidean_len = np.linalg.norm(direction)
        seg_lengths[si] = euclidean_len
        if euclidean_len > 1e-10:
            seg_directions[si] = direction / euclidean_len

        path_len = 0.0
        for k in range(1, len(pts)):
            path_len += np.linalg.norm(pts[k] - pts[k - 1])
        seg_path_lengths[si] = path_len

    total_cable = float(seg_path_lengths.sum())
    max_seg_len = float(seg_lengths.max()) if seg_lengths.max() > 0 else 1.0

    # Subtree cable lengths (bottom-up).
    bfs_order = []
    q = deque([0])
    while q:
        s = q.popleft()
        bfs_order.append(s)
        for c in segments[s]["child_segments"]:
            q.append(c)
    for s in reversed(bfs_order):
        subtree_cable[s] = seg_path_lengths[s]
        for c in segments[s]["child_segments"]:
            subtree_cable[s] += subtree_cable[c]
    max_subtree_cable = float(subtree_cable.max()) if subtree_cable.max() > 0 else 1.0

    max_depth = max((seg["depth"] for seg in segments), default=1)
    max_depth = max(max_depth, 1)
    max_log_radius = np.log1p(seg_mean_radii.max()) if seg_mean_radii.max() > 0 else 1.0
    max_log_nodes = np.log1p(seg_node_counts.max()) if seg_node_counts.max() > 1 else 1.0

    # Soma position (root segment's first node) and bounding-box extent
    # for soma-centered, extent-normalized absolute positions.
    root_nodes = segments[0]["node_indices"]
    soma_pos = positions[root_nodes[0]].copy()
    extent = positions.max(axis=0) - positions.min(axis=0)
    extent = np.maximum(extent, 1e-6)

    return {
        "seg_midpoints": seg_midpoints,
        "seg_directions": seg_directions,
        "seg_lengths": seg_lengths,
        "seg_path_lengths": seg_path_lengths,
        "seg_mean_radii": seg_mean_radii,
        "seg_node_counts": seg_node_counts,
        "subtree_cable": subtree_cable,
        "strahler": strahler,
        "total_cable": total_cable,
        "max_seg_len": max_seg_len,
        "max_subtree_cable": max_subtree_cable,
        "max_depth": max_depth,
        "max_strahler": max_strahler,
        "max_log_radius": max_log_radius,
        "max_log_nodes": max_log_nodes,
        "soma_pos": soma_pos,
        "extent": extent,
    }


def _compute_segment_feature_vector(
    si, segments, seg_props, branch_feat_dim=15,
):
    """Compute the 15D feature vector for a single segment.

    Args:
        si: segment index.
        segments: list of segment dicts.
        seg_props: output of _compute_segment_properties().
        branch_feat_dim: feature dim (15).

    Returns:
        (branch_feat_dim,) float32 feature vector.
    """
    seg = segments[si]
    feat = np.zeros(branch_feat_dim, dtype=np.float32)
    sd = seg_props["seg_directions"]
    sl = seg_props["seg_lengths"]
    sp = seg_props["seg_path_lengths"]
    sr = seg_props["seg_mean_radii"]
    sn = seg_props["seg_node_counts"]
    sc = seg_props["subtree_cable"]
    st = seg_props["strahler"]

    parent_si = seg["parent_segment"]

    # 0-2: Direction in parent's local frame.
    if parent_si >= 0:
        parent_dir = sd[parent_si]
        p_norm = np.linalg.norm(parent_dir)
        if p_norm > 1e-10:
            e1 = parent_dir / p_norm
            gp_si = segments[parent_si]["parent_segment"]
            if gp_si >= 0:
                ref = sd[gp_si]
            else:
                abs_e1 = np.abs(e1)
                min_axis = int(np.argmin(abs_e1))
                ref = np.zeros(3)
                ref[min_axis] = 1.0
            e2 = ref - np.dot(ref, e1) * e1
            e2_norm = np.linalg.norm(e2)
            if e2_norm > 1e-10:
                e2 /= e2_norm
            else:
                abs_e1 = np.abs(e1)
                min_axis = int(np.argmin(abs_e1))
                ref = np.zeros(3)
                ref[min_axis] = 1.0
                e2 = ref - np.dot(ref, e1) * e1
                e2 /= np.linalg.norm(e2)
            e3 = np.cross(e1, e2)
            child_dir = sd[si]
            feat[0] = np.dot(child_dir, e1)
            feat[1] = np.dot(child_dir, e2)
            feat[2] = np.dot(child_dir, e3)
        else:
            feat[0:3] = sd[si]
    else:
        feat[0:3] = sd[si]

    # 3: Length normalized.
    feat[3] = sl[si] / seg_props["max_seg_len"]
    # 4: Path length / cable length.
    feat[4] = sp[si] / max(seg_props["total_cable"], 1e-10)
    # 5: Tortuosity.
    if sl[si] > 1e-10:
        tort = sp[si] / sl[si] - 1.0
        feat[5] = min(tort, 5.0) / 5.0
    # 6: Mean radius (log1p-normalized).
    feat[6] = np.log1p(sr[si]) / seg_props["max_log_radius"]
    # 7: Node count (log1p-normalized).
    feat[7] = np.log1p(sn[si]) / seg_props["max_log_nodes"]
    # 8: Segment depth (normalized).
    feat[8] = seg["depth"] / seg_props["max_depth"]
    # 9: Strahler order (normalized).
    feat[9] = st[si] / seg_props["max_strahler"]
    # 10: Subtree cable length (normalized).
    feat[10] = sc[si] / seg_props["max_subtree_cable"]
    # 11: Torsion relative to parent.
    if parent_si >= 0:
        gp_si = segments[parent_si]["parent_segment"]
        if gp_si >= 0:
            v1 = sd[gp_si]
            v2 = sd[parent_si]
            v3 = sd[si]
            n1 = np.cross(v1, v2)
            n2 = np.cross(v2, v3)
            n1n = np.linalg.norm(n1)
            n2n = np.linalg.norm(n2)
            if n1n > 1e-10 and n2n > 1e-10:
                cos_t = np.clip(np.dot(n1 / n1n, n2 / n2n), -1, 1)
                feat[11] = np.arccos(cos_t) / np.pi
    # 12: Branch angle relative to parent.
    if parent_si >= 0:
        cos_a = np.clip(np.dot(sd[parent_si], sd[si]), -1, 1)
        feat[12] = np.arccos(cos_a) / np.pi
    # 13: Sibling angle.
    if parent_si >= 0:
        siblings = segments[parent_si]["child_segments"]
        for sib_si in siblings:
            if sib_si != si:
                cos_sib = np.clip(np.dot(sd[si], sd[sib_si]), -1, 1)
                feat[13] = np.arccos(cos_sib) / np.pi
                break
    # 14: Is terminal.
    feat[14] = 1.0 if len(seg["child_segments"]) == 0 else 0.0

    # 15-17: Absolute segment midpoint (soma-centered, extent-normalized).
    if branch_feat_dim >= 18:
        midpoint = seg_props["seg_midpoints"][si]
        soma_pos = seg_props["soma_pos"]
        extent = seg_props["extent"]
        feat[15:18] = (midpoint - soma_pos) / extent

    return feat


def _collect_descendant_segments(segments, root_si):
    """Return segment indices in the subtree rooted at ``root_si``."""
    out = []
    stack = [int(root_si)]
    while stack:
        si = stack.pop()
        out.append(si)
        for child in reversed(segments[si]["child_segments"]):
            stack.append(child)
    return out


def _select_summary_anchor_segments(
    selected_idx,
    segments,
    subtree_cable,
    max_summary_tokens,
    total_capacity,
):
    """Pick important internal segments to receive subtree-summary tokens."""
    if max_summary_tokens <= 0 or total_capacity <= len(selected_idx):
        return []

    candidates = [
        int(si) for si in selected_idx
        if len(segments[int(si)]["child_segments"]) > 0
    ]
    if not candidates:
        return []

    n_allow = max(0, total_capacity - len(selected_idx))
    n_pick = min(max_summary_tokens, len(candidates), n_allow)
    if n_pick <= 0:
        return []

    ranked = sorted(
        candidates,
        key=lambda si: (float(subtree_cable[si]), -int(segments[si]["depth"])),
        reverse=True,
    )
    return ranked[:n_pick]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MorphologyDataset(Dataset):
    """PyTorch Dataset for morphology encoder training.

    Each item returns per-neuron data needed for one forward pass:
    node features, mask, and global conditioning.
    """

    def __init__(
        self,
        node_features: torch.Tensor,
        node_mask: torch.Tensor,
        cable_lengths: torch.Tensor,
        neuroblast_ids: torch.Tensor,
        nt_probs: torch.Tensor,
        soma_positions: torch.Tensor,
        path_depths: torch.Tensor = None,
        path_child_indices: torch.Tensor = None,
        morpho_features: torch.Tensor = None,
        flow_ids: torch.Tensor = None,
        connectivity_tags: torch.Tensor = None,
        parent_token_idx: torch.Tensor = None,
    ):
        """
        Args:
            node_features: (M, K, feat_dim) per-node features.
            node_mask: (M, K) validity mask.
            cable_lengths: (M,) total cable length.
            neuroblast_ids: (M,) long, hemilineage group index.
            nt_probs: (M, 6) NT probability vectors.
            soma_positions: (M, 3) normalized soma positions.
            path_depths: (M, K) long — segment depths for TreePathPE.
            path_child_indices: (M, K) long — child rank for TreePathPE.
            morpho_features: (M, D) optional hand-crafted morphology features.
            flow_ids: (M,) long, flow type index (0=intrinsic, 1=afferent, 2=efferent, 3=unknown).
            connectivity_tags: (M, n_tags) float, binary connectivity tag features.
            parent_token_idx: (M, K) long — index of parent token (-1 for root).
        """
        self.node_features = node_features
        self.node_mask = node_mask
        self.cable_lengths = cable_lengths
        self.neuroblast_ids = neuroblast_ids
        self.nt_probs = nt_probs
        self.soma_positions = soma_positions
        self.path_depths = path_depths
        self.path_child_indices = path_child_indices
        self.morpho_features = morpho_features
        self.flow_ids = flow_ids
        self.connectivity_tags = connectivity_tags
        self.parent_token_idx = parent_token_idx

        # Variable-length branch data: set by setup_varlen().
        self.seq_lengths = None
        self._varlen_node_features = None
        self._varlen_path_depths = None
        self._varlen_path_child_indices = None
        self._varlen_parent_token_idx = None
        self._varlen_token_type = None
        self._varlen_summary_anchor_segment_idx = None
        self._varlen_summary_level = None
        self._varlen_sort_indices = None

    def setup_varlen(self, varlen_data: dict, sort_by_length: bool = True,
                     max_segments: int = 0):
        """Configure variable-length branch sequences.

        Stores list-of-tensors for per-neuron variable-length data.
        Optionally sorts all data by ascending sequence length for natural
        bucketing (contiguous slices have similar lengths → minimal padding).

        Args:
            varlen_data: dict from build_branch_sequences_varlen().
            sort_by_length: if True, reorder neurons by ascending length.
            max_segments: if >0, exclude neurons with more segments
                (prevents OOM from outlier neurons with 10K+ segments).
        """
        M = len(varlen_data["node_features_list"])
        self.seq_lengths = varlen_data["seq_lengths"]  # (M,) long
        self._varlen_node_features = varlen_data["node_features_list"]
        self._varlen_path_depths = varlen_data["path_depths_list"]
        self._varlen_path_child_indices = varlen_data["path_child_indices_list"]
        self._varlen_parent_token_idx = varlen_data["parent_token_idx_list"]
        self._varlen_token_type = varlen_data.get("token_type_list")
        self._varlen_summary_anchor_segment_idx = varlen_data.get(
            "summary_anchor_segment_idx_list")
        self._varlen_summary_level = varlen_data.get("summary_level_list")

        if sort_by_length:
            sort_idx = torch.argsort(self.seq_lengths).long()
            self._varlen_sort_indices = sort_idx

            # Reorder all list-based data.
            self._varlen_node_features = [self._varlen_node_features[i] for i in sort_idx]
            self._varlen_path_depths = [self._varlen_path_depths[i] for i in sort_idx]
            self._varlen_path_child_indices = [self._varlen_path_child_indices[i] for i in sort_idx]
            self._varlen_parent_token_idx = [self._varlen_parent_token_idx[i] for i in sort_idx]
            if self._varlen_token_type is not None:
                self._varlen_token_type = [self._varlen_token_type[i] for i in sort_idx]
            if self._varlen_summary_anchor_segment_idx is not None:
                self._varlen_summary_anchor_segment_idx = [
                    self._varlen_summary_anchor_segment_idx[i] for i in sort_idx
                ]
            if self._varlen_summary_level is not None:
                self._varlen_summary_level = [
                    self._varlen_summary_level[i] for i in sort_idx
                ]
            self.seq_lengths = self.seq_lengths[sort_idx]

            # Reorder all tensor-based data.
            self.cable_lengths = self.cable_lengths[sort_idx]
            self.neuroblast_ids = self.neuroblast_ids[sort_idx]
            self.nt_probs = self.nt_probs[sort_idx]
            self.soma_positions = self.soma_positions[sort_idx]
            if self.flow_ids is not None:
                self.flow_ids = self.flow_ids[sort_idx]
            if self.connectivity_tags is not None:
                self.connectivity_tags = self.connectivity_tags[sort_idx]
            if self.morpho_features is not None:
                self.morpho_features = self.morpho_features[sort_idx]
            # node_features/node_mask are placeholders for varlen — set to 0-len.
            # Batches are built from _varlen_node_features via _build_batch_varlen.
            self.node_features = torch.zeros(M, 0, self._varlen_node_features[0].shape[-1])
            self.node_mask = torch.zeros(M, 0, dtype=torch.bool)
            self.path_depths = None
            self.path_child_indices = None
            self.parent_token_idx = None

    @property
    def is_varlen(self) -> bool:
        """True if dataset uses variable-length branch sequences."""
        return self.seq_lengths is not None

    def to_device(self, device: torch.device):
        """Move all dataset tensors to device in-place."""
        self.node_features = self.node_features.to(device)
        self.node_mask = self.node_mask.to(device)
        self.cable_lengths = self.cable_lengths.to(device)
        self.neuroblast_ids = self.neuroblast_ids.to(device)
        self.nt_probs = self.nt_probs.to(device)
        self.soma_positions = self.soma_positions.to(device)
        if self.path_depths is not None:
            self.path_depths = self.path_depths.to(device)
        if self.path_child_indices is not None:
            self.path_child_indices = self.path_child_indices.to(device)
        if self.morpho_features is not None:
            self.morpho_features = self.morpho_features.to(device)
        if self.flow_ids is not None:
            self.flow_ids = self.flow_ids.to(device)
        if self.connectivity_tags is not None:
            self.connectivity_tags = self.connectivity_tags.to(device)
        if self.parent_token_idx is not None:
            self.parent_token_idx = self.parent_token_idx.to(device)

    def strip_spatial(self):
        """Zero out ALL spatial/directional features from node features.

        Removes both local directions (dims 0-2) and absolute positions
        (dims 15-17) so the model sees only scalar morphometric features
        (length, depth, tortuosity, Strahler, angles, etc.). This is the
        'no_morpho' ablation — tests whether remaining scalar features
        carry connectivity signal beyond what conditioning provides.

        Note: dims 0-2 are SE(3)-invariant (local frame direction), but
        we zero them too because they still encode spatial branching
        structure that could predict connectivity.
        """
        self.node_features[:, :, 0:3] = 0.0
        if self.node_features.shape[-1] >= 18:
            self.node_features[:, :, 15:18] = 0.0
        # Also strip varlen data if present.
        if self._varlen_node_features is not None:
            for i in range(len(self._varlen_node_features)):
                self._varlen_node_features[i][:, 0:3] = 0.0
                if self._varlen_node_features[i].shape[-1] >= 18:
                    self._varlen_node_features[i][:, 15:18] = 0.0

    def strip_abs_position(self):
        """Zero out ONLY absolute soma-relative positions (dims 15-17).

        Keeps local directions (0-2) and scalar morphometrics (3-14).
        Tests how much the Transformer / MLP relies on global position
        information vs. local geometry / topology alone. Less aggressive
        than ``strip_spatial``, which also zeros local directions.
        """
        if self.node_features.shape[-1] >= 18:
            self.node_features[:, :, 15:18] = 0.0
        if self._varlen_node_features is not None:
            for i in range(len(self._varlen_node_features)):
                if self._varlen_node_features[i].shape[-1] >= 18:
                    self._varlen_node_features[i][:, 15:18] = 0.0

    def truncate(self, k_visible: int):
        """Truncate skeleton sequences to the first k_visible nodes.

        Zeros features and mask beyond position k_visible. This simulates
        partial skeleton observation for morphology completion experiments.

        Args:
            k_visible: number of visible nodes (growth-ordered prefix).
                Must be <= K (sequence length).
        """
        if self._varlen_node_features is not None:
            if k_visible <= 0:
                return
            for i in range(len(self._varlen_node_features)):
                L = int(self.seq_lengths[i].item())
                if L <= k_visible:
                    continue
                self._varlen_node_features[i] = self._varlen_node_features[i][:k_visible]
                if self._varlen_path_depths is not None:
                    self._varlen_path_depths[i] = self._varlen_path_depths[i][:k_visible]
                if self._varlen_path_child_indices is not None:
                    self._varlen_path_child_indices[i] = self._varlen_path_child_indices[i][:k_visible]
                if self._varlen_parent_token_idx is not None:
                    self._varlen_parent_token_idx[i] = self._varlen_parent_token_idx[i][:k_visible]
                if self._varlen_token_type is not None:
                    self._varlen_token_type[i] = self._varlen_token_type[i][:k_visible]
                if self._varlen_summary_anchor_segment_idx is not None:
                    self._varlen_summary_anchor_segment_idx[i] = (
                        self._varlen_summary_anchor_segment_idx[i][:k_visible]
                    )
                if self._varlen_summary_level is not None:
                    self._varlen_summary_level[i] = self._varlen_summary_level[i][:k_visible]
                self.seq_lengths[i] = min(L, k_visible)
            return

        K = self.node_features.shape[1]
        if k_visible <= 0 or k_visible >= K:
            return
        self.node_features[:, k_visible:] = 0.0
        self.node_mask[:, k_visible:] = False

    def __len__(self):
        return self.node_features.shape[0]

    def __getitem__(self, idx):
        item = {
            "node_features": self.node_features[idx],       # (K, feat_dim)
            "node_mask": self.node_mask[idx],                 # (K,)
            "cable_length": self.cable_lengths[idx],          # scalar
            "neuroblast_id": self.neuroblast_ids[idx],        # scalar
            "nt_probs": self.nt_probs[idx],                   # (6,)
            "soma_position": self.soma_positions[idx],        # (3,)
        }
        if self.path_depths is not None:
            item["path_depths"] = self.path_depths[idx]  # (K,)
        if self.path_child_indices is not None:
            item["path_child_indices"] = self.path_child_indices[idx]  # (K,)
        if self.flow_ids is not None:
            item["flow_id"] = self.flow_ids[idx]                       # scalar
        if self.connectivity_tags is not None:
            item["connectivity_tags"] = self.connectivity_tags[idx]    # (n_tags,)
        if self.morpho_features is not None:
            item["morpho_summary"] = self.morpho_features[idx]        # (25,)
        if self.parent_token_idx is not None:
            item["parent_token_idx"] = self.parent_token_idx[idx]      # (K,)
        return item


def generate_synthetic_sequences(
    n_neurons: int = 50,
    n_neuroblasts: int = 5,
    k_nodes: int = 32,
    seed: int = 42,
    node_feat_dim: int = 7,
) -> dict:
    """Generate synthetic morphology data for smoke testing.

    Creates random tree-like sequences with inter-neuroblast connectivity
    signal: neurons in the same NB get correlated morphological features.

    Returns:
        dict with all fields needed for MorphologyDataset + connectivity.
    """
    rng = np.random.default_rng(seed)
    neurons_per_nb = n_neurons // n_neuroblasts

    node_features = np.zeros((n_neurons, k_nodes, node_feat_dim), dtype=np.float32)
    node_mask = np.ones((n_neurons, k_nodes), dtype=bool)
    cable_lengths = np.zeros(n_neurons, dtype=np.float32)
    neuroblast_ids = np.zeros(n_neurons, dtype=np.int64)
    soma_positions = np.zeros((n_neurons, 3), dtype=np.float32)
    nt_probs = np.zeros((n_neurons, 6), dtype=np.float32)

    for nb in range(n_neuroblasts):
        # NB-level centroid and shape bias.
        nb_center = rng.uniform(-1, 1, size=3).astype(np.float32)
        nb_direction = rng.standard_normal(3).astype(np.float32)
        nb_direction /= (np.linalg.norm(nb_direction) + 1e-8)
        nb_nt = rng.dirichlet(np.ones(6)).astype(np.float32)

        for j in range(neurons_per_nb):
            idx = nb * neurons_per_nb + j
            if idx >= n_neurons:
                break

            neuroblast_ids[idx] = nb
            soma_positions[idx] = nb_center + rng.normal(0, 0.1, size=3).astype(np.float32)
            nt_probs[idx] = nb_nt + rng.normal(0, 0.05, size=6).astype(np.float32)
            nt_probs[idx] = np.clip(nt_probs[idx], 0, 1)

            # Build a random walk skeleton rooted at soma.
            positions = np.zeros((k_nodes, 3), dtype=np.float32)
            positions[0] = 0.0  # relative to soma
            geodesic = np.zeros(k_nodes, dtype=np.float32)
            depth_arr = np.zeros(k_nodes, dtype=np.float32)

            for k in range(1, k_nodes):
                # Biased random walk in NB direction.
                step = (rng.standard_normal(3) * 0.3 + nb_direction * 0.2).astype(np.float32)
                positions[k] = positions[k - 1] + step
                geodesic[k] = geodesic[k - 1] + np.linalg.norm(step)
                depth_arr[k] = k

            # Normalize.
            extent = positions.max(axis=0) - positions.min(axis=0)
            extent = np.maximum(extent, 1e-6)
            rel_pos = positions / extent
            max_geo = geodesic.max() if geodesic.max() > 0 else 1.0
            max_depth = depth_arr.max() if depth_arr.max() > 0 else 1.0

            node_features[idx, :, 0:3] = rel_pos
            node_features[idx, :, 3] = geodesic / max_geo
            node_features[idx, :, 4] = depth_arr / max_depth
            node_features[idx, :, 5] = (rng.random(k_nodes) > 0.8).astype(np.float32)
            node_features[idx, :, 6] = rng.random(k_nodes).astype(np.float32) * 0.5
            if node_feat_dim >= 10:
                node_features[idx, :, 7] = rng.random(k_nodes).astype(np.float32)  # radius
                node_features[idx, :, 8] = np.linspace(0, 1, k_nodes)              # branch_index
                node_features[idx, :, 9] = rng.random(k_nodes).astype(np.float32)  # subtree_size
            if node_feat_dim >= 15:
                node_features[idx, :, 10] = rng.random(k_nodes).astype(np.float32)  # parent_edge_len
                node_features[idx, :, 11] = rng.random(k_nodes).astype(np.float32)  # branch_angle
                node_features[idx, :, 12] = rng.random(k_nodes).astype(np.float32)  # child_angle_ratio
                node_features[idx, :, 13] = rng.random(k_nodes).astype(np.float32)  # torsion
                node_features[idx, :, 14] = rng.random(k_nodes).astype(np.float32)  # sibling_count

            cable_lengths[idx] = geodesic[-1]

    # Advance the RNG exactly as the retired synthetic synapse-density
    # channel did (two draws per neuron), keeping the fields below unchanged.
    rng.uniform(0.5, 1.0, size=2 * n_neurons)

    # Synthetic flow IDs (0=intrinsic, 1=afferent, 2=efferent).
    flow_ids = rng.integers(0, 3, size=n_neurons).astype(np.int64)

    # Synthetic connectivity tags (8 binary features).
    connectivity_tags = (rng.random((n_neurons, 8)) > 0.5).astype(np.float32)

    # Build synthetic connectivity: same-NB = connected.
    pos_pairs = []
    for nb in range(n_neuroblasts):
        neurons_in_nb = [i for i in range(n_neurons) if neuroblast_ids[i] == nb]
        for a_idx in range(len(neurons_in_nb)):
            for b_idx in range(a_idx + 1, len(neurons_in_nb)):
                pos_pairs.append((neurons_in_nb[a_idx], neurons_in_nb[b_idx]))

    # Synthetic path info for TreePathPE (linear chain: depth=position, child_rank=0).
    path_depths = np.clip(np.arange(k_nodes), 0, 31).astype(np.int64)
    path_depths = np.tile(path_depths, (n_neurons, 1))
    path_child_indices = np.zeros((n_neurons, k_nodes), dtype=np.int64)

    return {
        "node_features": torch.from_numpy(node_features),
        "node_mask": torch.from_numpy(node_mask),
        "cable_lengths": torch.from_numpy(cable_lengths),
        "neuroblast_ids": torch.from_numpy(neuroblast_ids),
        "nt_probs": torch.from_numpy(nt_probs),
        "soma_positions": torch.from_numpy(soma_positions),
        "path_depths": torch.from_numpy(path_depths),
        "path_child_indices": torch.from_numpy(path_child_indices),
        "flow_ids": torch.from_numpy(flow_ids),
        "connectivity_tags": torch.from_numpy(connectivity_tags),
        "pos_pairs": pos_pairs,
        "n_neurons": n_neurons,
        "n_neuroblasts": n_neuroblasts,
    }


def generate_synthetic_branch_sequences(
    n_neurons: int = 50,
    n_neuroblasts: int = 5,
    k_branches: int = 32,
    branch_feat_dim: int = 15,
    seed: int = 42,
    traversal_order: str = "dfs",
) -> dict:
    """Generate synthetic branch-segment data for smoke testing.

    Creates random branch-segment sequences with tree structure metadata.
    Each segment has 15D features matching the real branch tokenization layout:
        0-2: direction (unit vector in parent frame)
        3: length, 4: path_ratio, 5: tortuosity, 6: mean_radius,
        7: node_count, 8: depth, 9: strahler, 10: subtree_cable,
        11: torsion, 12: branch_angle, 13: sibling_angle, 14: is_terminal

    Args:
        n_neurons: number of synthetic neurons.
        n_neuroblasts: number of neuroblast groups.
        k_branches: segments per neuron.
        branch_feat_dim: feature dimensions per segment (15).
        seed: random seed.

    Returns:
        dict with all fields needed for MorphologyDataset + connectivity.
    """
    rng = np.random.default_rng(seed)
    neurons_per_nb = n_neurons // n_neuroblasts

    node_features = np.zeros((n_neurons, k_branches, branch_feat_dim), dtype=np.float32)
    node_mask = np.ones((n_neurons, k_branches), dtype=bool)
    cable_lengths = np.zeros(n_neurons, dtype=np.float32)
    neuroblast_ids = np.zeros(n_neurons, dtype=np.int64)
    soma_positions = np.zeros((n_neurons, 3), dtype=np.float32)
    nt_probs = np.zeros((n_neurons, 6), dtype=np.float32)
    path_depths = np.zeros((n_neurons, k_branches), dtype=np.int64)
    path_child_indices = np.zeros((n_neurons, k_branches), dtype=np.int64)
    parent_token_idx = np.full((n_neurons, k_branches), -1, dtype=np.int64)

    for nb in range(n_neuroblasts):
        nb_center = rng.uniform(-1, 1, size=3).astype(np.float32)
        nb_direction = rng.standard_normal(3).astype(np.float32)
        nb_direction /= (np.linalg.norm(nb_direction) + 1e-8)
        nb_nt = rng.dirichlet(np.ones(6)).astype(np.float32)

        for j in range(neurons_per_nb):
            idx = nb * neurons_per_nb + j
            if idx >= n_neurons:
                break

            neuroblast_ids[idx] = nb
            soma_positions[idx] = nb_center + rng.normal(0, 0.1, size=3).astype(np.float32)
            nt_probs[idx] = nb_nt + rng.normal(0, 0.05, size=6).astype(np.float32)
            nt_probs[idx] = np.clip(nt_probs[idx], 0, 1)

            # Build a synthetic branching tree of segments.
            # Track parent token index for tree-AR training.
            total_cable = 0.0
            current_depth = 0
            last_token_at_depth = {}  # depth -> last token index at that depth
            # Track accumulated positions per depth for absolute position dims.
            pos_at_depth = {0: np.zeros(3, dtype=np.float32)}
            for k in range(k_branches):
                # Direction: biased by NB direction + noise.
                direction = (nb_direction * 0.5 + rng.standard_normal(3) * 0.5).astype(np.float32)
                d_norm = np.linalg.norm(direction)
                if d_norm > 1e-8:
                    direction /= d_norm
                node_features[idx, k, 0:3] = direction

                seg_len = rng.uniform(0.05, 0.5)
                total_cable += seg_len
                node_features[idx, k, 3] = seg_len         # length (will normalize later)
                node_features[idx, k, 4] = 0.0              # path_ratio (set below)
                node_features[idx, k, 5] = rng.uniform(0, 0.3)  # tortuosity
                node_features[idx, k, 6] = rng.uniform(0, 1)    # mean_radius
                node_features[idx, k, 7] = rng.uniform(0, 1)    # node_count
                node_features[idx, k, 8] = 0.0              # depth (set below)
                node_features[idx, k, 9] = rng.uniform(0, 1)    # strahler
                node_features[idx, k, 10] = rng.uniform(0, 1)   # subtree_cable
                node_features[idx, k, 11] = rng.uniform(0, 1)   # torsion
                node_features[idx, k, 12] = rng.uniform(0, 1)   # branch_angle
                node_features[idx, k, 13] = rng.uniform(0, 1)   # sibling_angle
                node_features[idx, k, 14] = 1.0 if rng.random() < 0.3 else 0.0  # is_terminal

                # Tree structure: simple binary tree simulation.
                if k == 0:
                    current_depth = 0
                    child_rank = 0
                    parent_token_idx[idx, k] = -1  # root has no parent
                else:
                    # Sometimes increase depth (fork), sometimes stay.
                    if rng.random() < 0.3 and current_depth < 15:
                        # Fork: parent is last token at current depth.
                        parent_token_idx[idx, k] = last_token_at_depth.get(
                            current_depth, k - 1)
                        current_depth += 1
                        child_rank = rng.integers(0, 3)
                    else:
                        # Continue: parent is previous token.
                        parent_token_idx[idx, k] = k - 1
                        child_rank = 0

                # Accumulate position for this segment.
                parent_pos = pos_at_depth.get(current_depth, np.zeros(3, dtype=np.float32))
                cur_pos = parent_pos + direction * seg_len
                pos_at_depth[current_depth] = cur_pos

                # 15-17: Accumulated position (soma-centered).
                if branch_feat_dim >= 18:
                    node_features[idx, k, 15:18] = cur_pos

                last_token_at_depth[current_depth] = k
                path_depths[idx, k] = min(current_depth, 31)
                path_child_indices[idx, k] = min(child_rank, 7)

            # Normalize length and set path_ratio.
            max_len = node_features[idx, :, 3].max()
            if max_len > 0:
                node_features[idx, :, 3] /= max_len
            if total_cable > 0:
                for k in range(k_branches):
                    node_features[idx, k, 4] = node_features[idx, k, 3] * max_len / total_cable

            # Normalize depth.
            max_depth = path_depths[idx].max()
            if max_depth > 0:
                node_features[idx, :, 8] = path_depths[idx].astype(np.float32) / max_depth

            cable_lengths[idx] = total_cable

    # BFS reorder: reorder tokens from DFS tree structure using BFS traversal.
    if traversal_order == "bfs":
        for idx in range(n_neurons):
            K = k_branches
            parent = parent_token_idx[idx, :K]
            # Build children lists.
            children_of = [[] for _ in range(K)]
            root = 0
            for i in range(K):
                p = parent[i]
                if 0 <= p < K:
                    children_of[p].append(i)
                else:
                    root = i
            # BFS traversal.
            perm = np.empty(K, dtype=np.int64)
            q = deque([root])
            pos = 0
            while q:
                node = q.popleft()
                perm[pos] = node
                pos += 1
                for ch in children_of[node]:
                    q.append(ch)
            if pos == K:
                # Apply permutation.
                node_features[idx] = node_features[idx][perm]
                path_depths[idx] = path_depths[idx][perm]
                path_child_indices[idx] = path_child_indices[idx][perm]
                # Rebuild parent_token_idx for new ordering.
                inv = np.empty(K, dtype=np.int64)
                inv[perm] = np.arange(K, dtype=np.int64)
                new_parent = np.full(K, -1, dtype=np.int64)
                for new_pos in range(K):
                    old_idx = perm[new_pos]
                    old_p = parent[old_idx]
                    if 0 <= old_p < K:
                        new_parent[new_pos] = inv[old_p]
                parent_token_idx[idx, :K] = new_parent

    # Synthetic flow IDs and connectivity tags.
    flow_ids = rng.integers(0, 3, size=n_neurons).astype(np.int64)
    connectivity_tags = (rng.random((n_neurons, 8)) > 0.5).astype(np.float32)

    # Build synthetic connectivity: same-NB = connected.
    pos_pairs = []
    for nb in range(n_neuroblasts):
        neurons_in_nb = [i for i in range(n_neurons) if neuroblast_ids[i] == nb]
        for a_idx in range(len(neurons_in_nb)):
            for b_idx in range(a_idx + 1, len(neurons_in_nb)):
                pos_pairs.append((neurons_in_nb[a_idx], neurons_in_nb[b_idx]))

    return {
        "node_features": torch.from_numpy(node_features),
        "node_mask": torch.from_numpy(node_mask),
        "cable_lengths": torch.from_numpy(cable_lengths),
        "neuroblast_ids": torch.from_numpy(neuroblast_ids),
        "nt_probs": torch.from_numpy(nt_probs),
        "soma_positions": torch.from_numpy(soma_positions),
        "path_depths": torch.from_numpy(path_depths),
        "path_child_indices": torch.from_numpy(path_child_indices),
        "parent_token_idx": torch.from_numpy(parent_token_idx),
        "flow_ids": torch.from_numpy(flow_ids),
        "connectivity_tags": torch.from_numpy(connectivity_tags),
        "pos_pairs": pos_pairs,
        "n_neurons": n_neurons,
        "n_neuroblasts": n_neuroblasts,
    }
