"""Tiny CPU smoke-test config: the headline recipe on synthetic data.

Starts from ``configs/base_config.py`` plus the ``connectoformer_best``
overrides of ``configs/final_models_sweep.py`` (hybrid cross-attention
scorer, H16 hierarchical summary tokens, morpho-summary conditioning,
soft-distribution synapse-node loss + synapse ranking loss, dense-subset
training, neuron-holdout split with a val partition), then shrinks the
model, data and schedule so a full train/eval/checkpoint cycle runs in well
under a minute on CPU without any FlyWire data or W&B logging.

Usage:
    python scripts/train_morpho_encoder.py \\
        --config configs/smoke_config.py --output_dir /tmp/connectoformer_smoke
"""

import importlib.util as _ilu
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))


def _load(name):
    spec = _ilu.spec_from_file_location(f"_smoke_{name}", _os.path.join(_HERE, name))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Headline recipe: base config + connectoformer_best arm overrides.
globals().update({k: v for k, v in vars(_load("base_config.py")).items() if k.isupper()})
_final = _load("final_models_sweep.py")
globals().update({k.upper(): v for k, v in {**_final._COMMON, **_final._BEST_MODEL}.items()})
del _final

# --- Synthetic data (no FlyWire files needed) ---
USE_REAL_DATA = False
N_NEURONS = 100
N_NEUROBLASTS = 5
K_BRANCHES = 32                  # synthetic segments per neuron

# --- Tiny model ---
D_MODEL = 32
N_HEADS = 2
N_LAYERS = 2
FFN_DIM = 64
EMBEDDING_DIM = 64
SCORER_HIDDEN_DIM = 32
CROSS_ATTN_N_HEADS = 2
CROSS_ATTN_FFN_DIM = 64
CROSS_ATTN_EMB_DIM = 8
CROSS_ATTN_SCORE_K = 16
CROSS_ATTN_CHUNK_SIZE = 32
CROSS_ATTN_REDUCE_CHUNK_K = 16

# --- Short schedule, small batches ---
EPOCHS = 3
WARMUP_EPOCHS = 1
BATCH_SIZE = 32
VARLEN_CHUNK_TOKEN_BUDGET = 0
CONN_SUBSET_SIZE = 64
N_POS_PAIRS = 128
N_NEG_PAIRS = 128
SYNAPSE_NODE_TRAIN_MAX_PAIRS = 16
SYNAPSE_RANKING_TRAIN_MAX_PAIRS = 16

# --- Frequent, cheap eval ---
EVAL_EVERY = 1
FAST_EVAL_EVERY = 1
FULL_EVAL_EVERY = 3
LOG_EVERY = 1
EVAL_N_POS = 64
EVAL_N_NEG = 64

# --- CPU runtime, no remote logging ---
USE_AMP = False
USE_COMPILE = False
GRADIENT_CHECKPOINTING = False
WANDB_PROJECT = ""
WANDB_RUN_NAME = ""
WANDB_GROUP = ""
