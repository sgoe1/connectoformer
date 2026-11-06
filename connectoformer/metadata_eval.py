"""Metadata-based evaluation metrics for Morphology Encoder.

Pure numpy/sklearn functions — no torch/model dependencies. Same pattern
as stratified_eval.py.

Metrics:
1. Cell type retrieval P@k — do same-type neurons cluster in embedding space?
2. Connectivity tag linear probe — do embeddings predict network motif tags?
3. Flow classification linear probe — do embeddings capture flow direction?
"""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score


def cell_type_retrieval(
    embeddings: np.ndarray,
    cell_type_ids: np.ndarray,
    k_values: tuple = (1, 5, 10),
    min_type_count: int = 5,
) -> dict:
    """Precision@k for cell type retrieval in embedding space.

    For each neuron with a known type, query K nearest neighbors and
    measure the fraction sharing the same type.

    Args:
        embeddings: (M, E) L2-normalized embeddings.
        cell_type_ids: (M,) integer type IDs. -1 = unknown.
        k_values: tuple of K values for P@k.
        min_type_count: minimum neurons per type to include.

    Returns:
        dict with "type_p@1", "type_p@5", "type_p@10",
        "type_n_neurons", "type_n_types".
    """
    # Filter to neurons with known types.
    known_mask = cell_type_ids >= 0
    if known_mask.sum() < 2:
        return {}

    known_idx = np.where(known_mask)[0]
    known_types = cell_type_ids[known_idx]

    # Filter to types with enough members.
    type_ids, counts = np.unique(known_types, return_counts=True)
    valid_types = set(type_ids[counts >= min_type_count])
    if len(valid_types) == 0:
        return {}

    valid_mask = np.array([t in valid_types for t in known_types])
    valid_idx = known_idx[valid_mask]
    valid_types_arr = known_types[valid_mask]

    if len(valid_idx) < 2:
        return {}

    # L2-normalize embeddings.
    emb = embeddings[valid_idx].copy()
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    emb /= norms

    # Build KDTree and query.
    max_k = max(k_values)
    tree = cKDTree(emb)
    # Query max_k + 1 because the closest neighbor is the point itself.
    _, indices = tree.query(emb, k=max_k + 1)

    results = {}
    for k in k_values:
        # Exclude self (column 0), take columns 1..k.
        neighbor_idx = indices[:, 1:k + 1]
        neighbor_types = valid_types_arr[neighbor_idx]
        query_types = valid_types_arr[:, None]
        matches = (neighbor_types == query_types).mean(axis=1)
        results[f"type_p@{k}"] = float(matches.mean())

    results["type_n_neurons"] = len(valid_idx)
    results["type_n_types"] = len(valid_types)
    return results


def connectivity_tag_probe(
    embeddings: np.ndarray,
    tag_matrix: np.ndarray,
    tag_names: list,
    train_mask: np.ndarray,
) -> dict:
    """Linear probe: predict connectivity tags from embeddings.

    Fits one LogisticRegression per tag on train neurons, evaluates
    AUROC on test neurons.

    Args:
        embeddings: (M, E) float embeddings.
        tag_matrix: (M, T) bool matrix of tag assignments.
        tag_names: list of T tag name strings.
        train_mask: (M,) bool — True for train neurons.

    Returns:
        dict with "tag_{name}_auroc" per tag and "tag_mean_auroc".
    """
    test_mask = ~train_mask

    # Need both train and test neurons.
    if train_mask.sum() < 10 or test_mask.sum() < 10:
        return {}

    X_train = embeddings[train_mask]
    X_test = embeddings[test_mask]

    results = {}
    aurocs = []
    for i, name in enumerate(tag_names):
        y_train = tag_matrix[train_mask, i].astype(int)
        y_test = tag_matrix[test_mask, i].astype(int)

        # Skip if degenerate (all same class in train or test).
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs")
        clf.fit(X_train, y_train)
        proba = clf.predict_proba(X_test)[:, 1]

        try:
            auc = float(roc_auc_score(y_test, proba))
        except ValueError:
            auc = 0.5

        results[f"tag_{name}_auroc"] = auc
        aurocs.append(auc)

    if aurocs:
        results["tag_mean_auroc"] = float(np.mean(aurocs))
    return results


def flow_classification_probe(
    embeddings: np.ndarray,
    flow_labels: np.ndarray,
    train_mask: np.ndarray,
) -> dict:
    """Linear probe: predict flow direction from embeddings.

    3 classes: intrinsic (0), afferent (1), efferent (2). -1 = unknown.

    Args:
        embeddings: (M, E) float embeddings.
        flow_labels: (M,) int labels. -1 = unknown (excluded).
        train_mask: (M,) bool — True for train neurons.

    Returns:
        dict with "flow_accuracy" and "flow_macro_f1".
    """
    # Filter to neurons with known flow labels in each split.
    known = flow_labels >= 0
    train_known = train_mask & known
    test_known = (~train_mask) & known

    if train_known.sum() < 10 or test_known.sum() < 10:
        return {}

    X_train = embeddings[train_known]
    y_train = flow_labels[train_known]
    X_test = embeddings[test_known]
    y_test = flow_labels[test_known]

    # Need at least 2 classes in both train and test.
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        return {}

    clf = LogisticRegression(
        max_iter=1000, C=1.0, solver="lbfgs",
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    return {
        "flow_accuracy": float(accuracy_score(y_test, y_pred)),
        "flow_macro_f1": float(f1_score(y_test, y_pred, average="macro")),
    }
