"""Frozen-encoder connectivity probe for C. elegans.

Trains a lightweight MLP scorer on frozen Drosophila encoder embeddings
to predict C. elegans connectivity. Tests whether the encoder learned
transferable morphological representations.

The probe is intentionally simple (2-layer MLP, ~10K params) to ensure
the connectivity signal comes from the representations, not the probe's
capacity.

Usage (standalone):
    python eval/celegans/probe.py \
        --embeddings results/celegans_eval/embeddings.npz \
        --data-dir data/celegans_witvliet

Usage (from evaluate.py):
    from eval.celegans.probe import train_probe
    results = train_probe(embeddings, conn_target, device)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score


class ConnectivityProbe(nn.Module):
    """Lightweight bilinear probe for connectivity from frozen embeddings.

    Architecture: embedding → MLP → src/tgt projections → bilinear score.
    Same structure as the Drosophila ConnectivityScorer but trained from
    scratch on C. elegans pairs.
    """

    def __init__(self, embedding_dim: int, hidden_dim: int = 64, proj_dim: int = 32):
        super().__init__()
        self.src_proj = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.tgt_proj = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.bilinear = nn.Bilinear(proj_dim, proj_dim, 1)

    def forward(self, emb_src: torch.Tensor, emb_tgt: torch.Tensor) -> torch.Tensor:
        """Score connectivity between source and target embeddings.

        Args:
            emb_src: (P, E) source neuron embeddings.
            emb_tgt: (P, E) target neuron embeddings.

        Returns:
            (P,) logit scores.
        """
        src = self.src_proj(emb_src)
        tgt = self.tgt_proj(emb_tgt)
        return self.bilinear(src, tgt).squeeze(-1)


def _filter_pairs_to_valid(pos_src, pos_tgt, neg_src, neg_tgt, valid_mask, verbose):
    """Drop pairs where either endpoint lacks a valid SWC."""
    if valid_mask is None:
        return pos_src, pos_tgt, neg_src, neg_tgt
    valid_idx = valid_mask.nonzero(as_tuple=True)[0]
    valid_set = set(valid_idx.tolist())
    pos_keep = torch.tensor([
        i for i in range(len(pos_src))
        if pos_src[i].item() in valid_set and pos_tgt[i].item() in valid_set
    ])
    neg_keep = torch.tensor([
        i for i in range(len(neg_src))
        if neg_src[i].item() in valid_set and neg_tgt[i].item() in valid_set
    ])
    if verbose:
        print(f"  After filtering to valid neurons: {len(pos_keep)} pos, "
              f"{len(neg_keep)} neg pairs")
    return pos_src[pos_keep], pos_tgt[pos_keep], neg_src[neg_keep], neg_tgt[neg_keep]


def build_kfold_splits(
    conn_target,
    device: torch.device,
    valid_mask: torch.Tensor = None,
    n_folds: int = 5,
    seed: int = 42,
    neg_pos_ratio: int = 3,
    verbose: bool = True,
) -> list:
    """Build K neuron-disjoint cross-validation folds.

    Partitions neurons (not pairs) into K random folds. For each fold k:
      - test pairs: both endpoints in fold k
      - train pairs: both endpoints in other K-1 folds
      - boundary pairs (one endpoint in fold k, other elsewhere): dropped

    Negatives are subsampled to neg_pos_ratio * positives separately per
    fold, in both train and test, to keep class balance manageable.

    Returns a list of K split dicts ready for _fit_probe().
    """
    rng = np.random.RandomState(seed)
    pos_src, pos_tgt, neg_src, neg_tgt = conn_target.get_all_pairs()
    pos_src, pos_tgt, neg_src, neg_tgt = _filter_pairs_to_valid(
        pos_src, pos_tgt, neg_src, neg_tgt, valid_mask, verbose)

    all_neurons = sorted(
        set(pos_src.tolist()) | set(pos_tgt.tolist())
        | set(neg_src.tolist()) | set(neg_tgt.tolist())
    )
    n_neurons = len(all_neurons)
    perm = rng.permutation(n_neurons)
    fold_of = {}
    for i, idx in enumerate(perm):
        fold_of[int(all_neurons[idx])] = i % n_folds

    pos_src_n = pos_src.numpy(); pos_tgt_n = pos_tgt.numpy()
    neg_src_n = neg_src.numpy(); neg_tgt_n = neg_tgt.numpy()

    if verbose:
        per_fold = {k: 0 for k in range(n_folds)}
        for f in fold_of.values():
            per_fold[f] += 1
        print(f"  K-fold neuron-disjoint split: {n_folds} folds over "
              f"{n_neurons} neurons "
              f"({min(per_fold.values())}-{max(per_fold.values())} per fold)")

    splits = []
    for k in range(n_folds):
        test_neurons = {n for n, f in fold_of.items() if f == k}
        train_neurons = {n for n, f in fold_of.items() if f != k}

        def both_in(s, t, ns):
            return int(s) in ns and int(t) in ns

        pos_train = np.array([both_in(s, t, train_neurons)
                              for s, t in zip(pos_src_n, pos_tgt_n)])
        pos_test = np.array([both_in(s, t, test_neurons)
                             for s, t in zip(pos_src_n, pos_tgt_n)])
        neg_train = np.array([both_in(s, t, train_neurons)
                              for s, t in zip(neg_src_n, neg_tgt_n)])
        neg_test = np.array([both_in(s, t, test_neurons)
                             for s, t in zip(neg_src_n, neg_tgt_n)])

        train_pos_idx = np.where(pos_train)[0]
        test_pos_idx = np.where(pos_test)[0]
        train_neg_pool = np.where(neg_train)[0]
        test_neg_pool = np.where(neg_test)[0]

        max_train_neg = max(1, len(train_pos_idx) * int(neg_pos_ratio))
        max_test_neg = max(1, len(test_pos_idx) * int(neg_pos_ratio))
        train_neg_sel = rng.permutation(len(train_neg_pool))[:max_train_neg]
        test_neg_sel = rng.permutation(len(test_neg_pool))[:max_test_neg]

        train_pos_t = torch.tensor(train_pos_idx, dtype=torch.long)
        test_pos_t = torch.tensor(test_pos_idx, dtype=torch.long)
        train_neg_t = torch.tensor(train_neg_pool[train_neg_sel], dtype=torch.long)
        test_neg_t = torch.tensor(test_neg_pool[test_neg_sel], dtype=torch.long)

        split = {
            "train_src_full": torch.cat([pos_src[train_pos_t], neg_src[train_neg_t]]).to(device),
            "train_tgt_full": torch.cat([pos_tgt[train_pos_t], neg_tgt[train_neg_t]]).to(device),
            "train_labels_full": torch.cat([
                torch.ones(len(train_pos_t)),
                torch.zeros(len(train_neg_t)),
            ]).to(device),
            "test_src": torch.cat([pos_src[test_pos_t], neg_src[test_neg_t]]).to(device),
            "test_tgt": torch.cat([pos_tgt[test_pos_t], neg_tgt[test_neg_t]]).to(device),
            "test_labels": torch.cat([
                torch.ones(len(test_pos_t)),
                torch.zeros(len(test_neg_t)),
            ]).to(device),
            "n_train_pos_full": len(train_pos_t),
            "n_train_neg_full": len(train_neg_t),
            "n_test_pos": len(test_pos_t),
            "n_test_neg": len(test_neg_t),
            "fold": k,
        }
        splits.append(split)
        if verbose:
            print(f"    fold {k}: train {split['n_train_pos_full']} pos / "
                  f"{split['n_train_neg_full']} neg | "
                  f"test {split['n_test_pos']} pos / {split['n_test_neg']} neg "
                  f"({len(test_neurons)} held-out neurons)")
    return splits


def _aggregate_kfold(fold_results: list) -> dict:
    """Mean ± SE across K folds plus pooled per-pair scores/labels.

    Two complementary aggregations:
      - per-fold mean ± SE for each scalar metric (test_auroc_mean, etc.)
      - pooled scores/labels concatenated across folds, with pooled
        test_auroc / test_ap computed once on the union. Boundary pairs
        whose endpoints fall in different folds are intentionally dropped,
        so this measures both-endpoints-unseen generalization rather than
        exhaustive leave-one-fold-out edge coverage.
    """
    if not fold_results:
        return {}
    scalar_keys = [k for k in fold_results[0]
                   if isinstance(fold_results[0][k], (int, float, np.floating))]
    agg = {}
    for k in scalar_keys:
        vals = np.array([float(r[k]) for r in fold_results if k in r])
        agg[f"{k}_mean"] = float(vals.mean())
        agg[f"{k}_se"] = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0

    # Pool scores and labels across folds for ROC/PR-curve plotting and
    # for a single pooled AUROC / AP estimator.
    if all("test_scores" in r and "test_labels" in r for r in fold_results):
        pooled_scores = np.concatenate([r["test_scores"] for r in fold_results])
        pooled_labels = np.concatenate([r["test_labels"] for r in fold_results])
        agg["test_scores"] = pooled_scores
        agg["test_labels"] = pooled_labels
        if len(np.unique(pooled_labels)) >= 2:
            agg["test_auroc"] = float(roc_auc_score(pooled_labels, pooled_scores))
            agg["test_ap"] = float(average_precision_score(pooled_labels, pooled_scores))
        else:
            agg["test_auroc"] = float("nan")
            agg["test_ap"] = float("nan")

    agg["n_folds"] = len(fold_results)
    agg["fold_test_aurocs"] = [float(r.get("test_auroc", float("nan")))
                                for r in fold_results]
    agg["fold_test_aps"] = [float(r.get("test_ap", float("nan")))
                             for r in fold_results]
    return agg


def _subsample_train_split(split: dict, train_pair_frac: float, seed: int) -> dict:
    """Subsample the training portion of a base split while keeping test fixed."""
    train_pair_frac = float(train_pair_frac)
    if not (0 < train_pair_frac <= 1):
        raise ValueError(f"train_pair_frac must be in (0, 1], got {train_pair_frac}")

    train_labels = split["train_labels_full"]
    pos_idx = (train_labels == 1).nonzero(as_tuple=True)[0]
    neg_idx = (train_labels == 0).nonzero(as_tuple=True)[0]

    gen = torch.Generator(device=train_labels.device)
    gen.manual_seed(int(seed))

    n_pos_keep = max(1, int(round(len(pos_idx) * train_pair_frac)))
    n_neg_keep = max(1, int(round(len(neg_idx) * train_pair_frac)))

    pos_sel = pos_idx[torch.randperm(len(pos_idx), generator=gen, device=train_labels.device)[:n_pos_keep]]
    neg_sel = neg_idx[torch.randperm(len(neg_idx), generator=gen, device=train_labels.device)[:n_neg_keep]]
    keep = torch.cat([pos_sel, neg_sel])
    keep = keep[torch.randperm(len(keep), generator=gen, device=train_labels.device)]

    return {
        "train_src": split["train_src_full"][keep],
        "train_tgt": split["train_tgt_full"][keep],
        "train_labels": split["train_labels_full"][keep],
        "test_src": split["test_src"],
        "test_tgt": split["test_tgt"],
        "test_labels": split["test_labels"],
        "n_train_pos": int(n_pos_keep),
        "n_train_neg": int(n_neg_keep),
        "n_test_pos": int(split["n_test_pos"]),
        "n_test_neg": int(split["n_test_neg"]),
        "train_pair_frac": train_pair_frac,
    }


def _fit_probe(
    embeddings: torch.Tensor,
    split: dict,
    device: torch.device,
    hidden_dim: int = 64,
    proj_dim: int = 32,
    lr: float = 1e-3,
    epochs: int = 200,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Train a probe on a provided split and return final-epoch metrics.

    The probe intentionally does not select checkpoints using test AUROC. The
    test fold is only evaluated for reporting, which keeps the K-fold estimate
    label-clean for paper-facing transfer curves.
    """
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    E = embeddings.shape[1]
    emb = embeddings.to(device).detach()
    probe = ConnectivityProbe(E, hidden_dim=hidden_dim, proj_dim=proj_dim).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_src = split["train_src"]
    train_tgt = split["train_tgt"]
    train_labels = split["train_labels"]
    test_src = split["test_src"]
    test_tgt = split["test_tgt"]
    test_labels = split["test_labels"]

    n_params = sum(p.numel() for p in probe.parameters())
    if verbose:
        print(f"  Probe params: {n_params:,}")

    for epoch in range(epochs):
        probe.train()

        perm = torch.randperm(len(train_src), device=device)
        src_shuf = train_src[perm]
        tgt_shuf = train_tgt[perm]
        lab_shuf = train_labels[perm]

        bs = min(2048, len(train_src))
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(train_src), bs):
            end = min(start + bs, len(train_src))
            scores = probe(emb[src_shuf[start:end]], emb[tgt_shuf[start:end]])
            loss = F.binary_cross_entropy_with_logits(scores, lab_shuf[start:end])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        if (epoch + 1) % 25 == 0 or epoch == epochs - 1:
            probe.eval()
            with torch.no_grad():
                train_scores = probe(emb[train_src], emb[train_tgt]).cpu().numpy()
                test_scores = probe(emb[test_src], emb[test_tgt]).cpu().numpy()
            train_auroc = roc_auc_score(train_labels.cpu(), train_scores)
            test_auroc = roc_auc_score(test_labels.cpu(), test_scores)
            if verbose:
                print(f"  Epoch {epoch+1:>3d}: loss={epoch_loss/max(n_batches, 1):.4f} "
                      f"train_auroc={train_auroc:.4f} test_auroc={test_auroc:.4f}")

    probe.eval()
    with torch.no_grad():
        train_scores = probe(emb[train_src], emb[train_tgt]).cpu().numpy()
        test_scores = probe(emb[test_src], emb[test_tgt]).cpu().numpy()

    results = {
        "train_auroc": float(roc_auc_score(train_labels.cpu(), train_scores)),
        "test_auroc": float(roc_auc_score(test_labels.cpu(), test_scores)),
        "train_ap": float(average_precision_score(train_labels.cpu(), train_scores)),
        "test_ap": float(average_precision_score(test_labels.cpu(), test_scores)),
        "n_train_pairs": int(len(train_src)),
        "n_test_pairs": int(len(test_src)),
        "n_train_pos": int(split["n_train_pos"]),
        "n_train_neg": int(split["n_train_neg"]),
        "n_test_pos": int(split["n_test_pos"]),
        "n_test_neg": int(split["n_test_neg"]),
        "probe_params": n_params,
        "test_scores": test_scores,
        "test_labels": test_labels.cpu().numpy(),
    }

    if verbose:
        print("\n  Probe results (final epoch; no test-set checkpoint selection):")
        print(f"    Train AUROC: {results['train_auroc']:.4f}")
        print(f"    Test AUROC:  {results['test_auroc']:.4f}")
        print(f"    Train AP:    {results['train_ap']:.4f}")
        print(f"    Test AP:     {results['test_ap']:.4f}")

    return results


def train_probe(
    embeddings: torch.Tensor,
    conn_target,
    device: torch.device,
    valid_mask: torch.Tensor = None,
    n_folds: int = 5,
    hidden_dim: int = 64,
    proj_dim: int = 32,
    lr: float = 1e-3,
    epochs: int = 200,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Train a connectivity probe via K-fold neuron-disjoint cross-validation.

    Every neuron is held out exactly once across K folds. Reports mean ± SE
    of train/test AUROC and AP across folds. This is the only probe
    evaluation path: the simpler transductive pair split was removed
    because it lets the probe exploit per-neuron embedding affinities seen
    during training, undermining the morphology-generalization claim.

    Args:
        embeddings: (M, E) frozen encoder embeddings.
        conn_target: CelegansConnectivityTarget with get_all_pairs().
        device: torch device.
        valid_mask: (M,) bool — only use neurons with valid SWC data.
        n_folds: number of cross-validation folds.
        hidden_dim, proj_dim, lr, epochs: probe architecture / training.
        seed: random seed for fold assignment.
        verbose: print progress.

    Returns:
        dict with {test_auroc,test_ap,...}_mean and _se across folds.
    """
    splits = build_kfold_splits(
        conn_target, device=device, valid_mask=valid_mask,
        n_folds=n_folds, seed=seed, verbose=verbose,
    )
    if not splits:
        return {}

    fold_results = []
    for k, split in enumerate(splits):
        if verbose:
            print(f"\n  --- Fold {k+1}/{n_folds} ---")
        run_split = _subsample_train_split(split, train_pair_frac=1.0,
                                            seed=seed + k)
        result = _fit_probe(
            embeddings=embeddings, split=run_split, device=device,
            hidden_dim=hidden_dim, proj_dim=proj_dim,
            lr=lr, epochs=epochs, seed=seed + k, verbose=verbose,
        )
        result["fold"] = k
        fold_results.append(result)

    agg = _aggregate_kfold(fold_results)
    if verbose:
        print(f"\n  K-fold results (n={len(fold_results)} folds, mean ± SE):")
        print(f"    test_auroc: {agg.get('test_auroc_mean', float('nan')):.4f} "
              f"± {agg.get('test_auroc_se', float('nan')):.4f}")
        print(f"    test_ap:    {agg.get('test_ap_mean', float('nan')):.4f} "
              f"± {agg.get('test_ap_se', float('nan')):.4f}")
    return agg


def train_probe_transfer_curve(
    embeddings: torch.Tensor,
    conn_target,
    device: torch.device,
    valid_mask: torch.Tensor = None,
    train_pair_fracs: tuple = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0),
    n_folds: int = 5,
    hidden_dim: int = 64,
    proj_dim: int = 32,
    lr: float = 1e-3,
    epochs: int = 200,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """K-fold transfer curve: per-fraction mean ± SE across N folds."""
    splits = build_kfold_splits(
        conn_target, device=device, valid_mask=valid_mask,
        n_folds=n_folds, seed=seed, verbose=verbose,
    )
    if not splits:
        return {}

    curve = []
    for frac in train_pair_fracs:
        frac = float(frac)
        if verbose:
            print(f"\n  Transfer curve: train_pair_frac={frac:.3f}")
        fold_results = []
        for k, split in enumerate(splits):
            # Reusing the same permutation seed makes smaller fractions strict
            # prefixes of larger fractions within each class and fold.
            run_split = _subsample_train_split(
                split, train_pair_frac=frac, seed=seed + k)
            result = _fit_probe(
                embeddings=embeddings, split=run_split, device=device,
                hidden_dim=hidden_dim, proj_dim=proj_dim,
                lr=lr, epochs=epochs, seed=seed + k, verbose=False,
            )
            fold_results.append(result)
        agg = _aggregate_kfold(fold_results)
        agg["train_pair_frac"] = frac
        curve.append(agg)
        if verbose:
            print(f"    frac={frac:.3f}: test_auroc "
                  f"{agg.get('test_auroc_mean', float('nan')):.4f} ± "
                  f"{agg.get('test_auroc_se', float('nan')):.4f}")

    best = max(curve, key=lambda x: x.get("test_auroc_mean", -1)) if curve else None
    return {
        "curve": curve,
        "best": best,
        "n_folds": n_folds,
        "split_seed": seed,
    }
