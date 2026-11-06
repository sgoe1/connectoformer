"""Fallback config for C. elegans zero-shot evaluation.

This is only used when the checkpoint does NOT contain a saved `config`
dict. Modern training (since v22) embeds `config` in the checkpoint, so
`evaluate.py` rebuilds the architecture from the checkpoint and ignores
this file. We keep it aligned with the current FlyWire base recipe so
fallback behavior is plausible for the most common case.

All conditioning is forced OFF inside `evaluate.py:load_checkpoint`
regardless of what's set here — cross-species eval is morphology-only.

Usage:
    python eval/celegans/evaluate.py \
        --config configs/celegans_eval_config.py \
        --checkpoint /path/to/checkpoint.pt
"""

# --- Data ---
USE_REAL_DATA = True

# --- Architecture (matches configs/base_config.py current Connectoformer) ---
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 6
FFN_DIM = 256
DROPOUT = 0.1
EMBEDDING_DIM = 256
SCORER_HIDDEN_DIM = 64
LEARNED_SUMMARY_SLOTS = 4

# --- Branch tokens (modern recipe — 18D with segment positions) ---
USE_BRANCH_TOKENS = True
K_BRANCHES = 128
BRANCH_FEAT_DIM = 18
INCLUDE_SEGMENT_POSITIONS = True
TREE_PE_MAX_DEPTH = 128
TREE_PE_MAX_CHILDREN = 8
TRAVERSAL_ORDER = "bfs"

# --- Variable-length branches ---
VARIABLE_LENGTH_BRANCHES = True
MAX_BRANCH_SEGMENTS = 32768
VARLEN_MAX_K = 2048

# --- Legacy node-token settings (only if a checkpoint forces them) ---
K_NODES = 128
NODE_FEAT_DIM = 15

# --- Cross-attention scorer ---
CROSS_ATTENTION_SCORER = True
HYBRID_CROSS_SCORER = True
CROSS_ATTN_N_LAYERS = 1
CROSS_ATTN_N_HEADS = 4
CROSS_ATTN_FFN_DIM = 256
CROSS_ATTN_EMB_DIM = 16
CROSS_ATTN_CHUNK_SIZE = 64
CROSS_ATTN_SCORE_K = 256
CROSS_ATTN_REDUCE_CHUNK_K = 64

# --- Attention mode ---
USE_CAUSAL_MASK = False

# --- Conditioning (all OFF — pure morphology cross-species eval) ---
INCLUDE_NEUROBLAST_ID = False
INCLUDE_NT_PROBS = False
INCLUDE_SOMA_POSITION = False
INCLUDE_CABLE_LENGTH = False
INCLUDE_FLOW = False
INCLUDE_CONNECTIVITY_TAGS = False
INCLUDE_MORPHO_SUMMARY = False

# --- Device ---
USE_AMP = False
USE_COMPILE = False
