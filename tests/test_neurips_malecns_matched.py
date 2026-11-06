import numpy as np
import torch

from scripts.neurips_malecns_matched import (
    _paired_bootstrap,
    pair_manifest_hash,
)


def _pairs():
    return {
        "pos_src": torch.tensor([1, 2]),
        "pos_tgt": torch.tensor([3, 4]),
        "hardneg_src": torch.tensor([5]),
        "hardneg_tgt": torch.tensor([6]),
        "easyneg_src": torch.tensor([7]),
        "easyneg_tgt": torch.tensor([8]),
    }


def test_pair_manifest_hash_is_deterministic_and_order_sensitive():
    pairs = _pairs()
    assert pair_manifest_hash(pairs) == pair_manifest_hash(_pairs())
    pairs["pos_src"] = torch.tensor([2, 1])
    assert pair_manifest_hash(pairs) != pair_manifest_hash(_pairs())


def test_paired_bootstrap_reports_model_a_minus_model_b():
    labels = np.array([1, 1, 0, 0], dtype=np.int8)
    stronger = np.array([0.9, 0.8, 0.2, 0.1])
    weaker = np.array([0.6, 0.4, 0.5, 0.3])
    result = _paired_bootstrap(
        labels,
        stronger,
        weaker,
        replicates=100,
        seed=42,
    )
    assert result["auroc_delta"] > 0
    assert result["ap_delta"] > 0
