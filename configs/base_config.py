"""Unified base config for Morphology Encoder experiments.

Incorporates all proven improvements from sweeps v14-v20:
  - Bidirectional encoder (v14: +7 AUROC over causal)
  - Hybrid cross-attention scorer (v15: pooled + cross-attn)
  - No spatial bias in scorer (v15: no benefit)
  - Variable-length branches up to 2048 tokens
  - Synapse ranking loss (v18: syn_node 0.45→0.63)
  - Dense subset training with hybrid sampling (v20: best hard_neg)
  - Streaming cross-attention backward (memory efficiency)
  - Hard negative training (50% from soma KNN)

All identity features (NB, NT, soma, flow) remain OFF by default.
Sweep configs override only what they're testing.

Usage:
    # With a sweep (the intended usage):
    SWEEP_CONFIG=configs/final_models_sweep.py sbatch --array=0-44 \
        scripts/run_morpho_sweep.slurm
"""

# --- Data ---
USE_REAL_DATA = True
K_NODES = 128
NODE_FEAT_DIM = 18              # 15D segment + 3D positions (auto-expanded)
SWC_DIR = ""                    # auto-detect
CACHE_DIR = ""                  # auto-detect

# --- Architecture ---
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 6
FFN_DIM = 256
DROPOUT = 0.1
EMBEDDING_DIM = 256             # = 2 * D_MODEL (no pool bottleneck)
SCORER_HIDDEN_DIM = 64
LEARNED_SUMMARY_SLOTS = 4

# --- Attention mode ---
USE_CAUSAL_MASK = False         # bidirectional (v14: +7 AUROC over causal)

# --- Branch tokens (18D with segment positions) ---
USE_BRANCH_TOKENS = True
K_BRANCHES = 128
BRANCH_FEAT_DIM = 18
INCLUDE_SEGMENT_POSITIONS = True
TREE_PE_MAX_DEPTH = 128
TREE_PE_MAX_CHILDREN = 8

# --- Variable-length branches ---
VARIABLE_LENGTH_BRANCHES = True     # use all segments up to varlen_max_k
MAX_BRANCH_SEGMENTS = 32768
VARLEN_MAX_K = 2048                 # cap outlier neurons

# --- Token ordering ---
TRAVERSAL_ORDER = "bfs"             # BFS: siblings consecutive

# --- Scorer (proven best: hybrid cross-attention) ---
CROSS_ATTENTION_SCORER = True       # per-pair cross-attention scoring
HYBRID_CROSS_SCORER = True          # pooled + cross-attn combined (v15+)
CROSS_ATTN_N_LAYERS = 1
CROSS_ATTN_N_HEADS = 4
CROSS_ATTN_FFN_DIM = 256
CROSS_ATTN_EMB_DIM = 16
CROSS_ATTN_CHUNK_SIZE = 64
CROSS_ATTN_SCORE_K = 128           # scorer-side token subsampling
CROSS_ATTN_REDUCE_CHUNK_K = 64
CROSS_ATTN_GROUP_MAX_NEURONS = 256
CROSS_ATTN_GROUP_MAX_PAIRS = 256
CROSS_ATTN_PROXIMITY_MODE = "centroid"  # "centroid" or "pairwise"
STREAM_CROSS_ATTN_TRAINING = False  # full backward (faster); flip True if OOM

# --- Dense subset training (v20: best hard_neg) ---
DENSE_SUBSET_TRAINING = True
DENSE_SUBSET_ANCHOR_FRAC = 0.25    # 25% global anchor pairs for diversity
DENSE_SUBSET_UNIFORM_FILL_FRAC = 0.15  # 15% uniform fill for coverage

# --- Synapse ranking loss (v18: syn_node 0.45→0.63) ---
SYNAPSE_RANKING_WEIGHT = 0.1
SYNAPSE_RANKING_MARGIN = 1.0
SYNAPSE_RANKING_TRAIN_MAX_PAIRS = 256

# --- Conditioning (all OFF by default — pure morphology) ---
# Cell-type features bypass morphological reasoning.
# v5 showed: no conditioning + real morphology = 0.84, shuffled = 0.50.
INCLUDE_NEUROBLAST_ID = False
INCLUDE_NT_PROBS = False
INCLUDE_SOMA_POSITION = False
INCLUDE_CABLE_LENGTH = False
INCLUDE_FLOW = False
INCLUDE_CONNECTIVITY_TAGS = False   # DISABLED: derived from connectivity graph (label leakage)

# --- Losses ---
CONN_WEIGHT = 1.0                   # connectivity BCE (always on)
SYNAPSE_NODE_TRAIN_MAX_PAIRS = 64

# --- Training ---
LR = 3e-4
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 20
EPOCHS = 1000                       # safety cap; early stopping should trigger first
# Throughput knobs (May 17 2026): with AMP+bf16 enabled and GPU memory
# previously underutilized at the old defaults, the headline cost on
# H100 was ~54s/epoch. New defaults below take ~3× speedup:
#   BATCH_SIZE 64 → 128             (more fwd/bwd in flight per step)
#   STREAM_CROSS_ATTN_TRAINING off  (full backward beats chunked when mem fits)
#   CONN_SUBSET_SIZE 6144 → 10240   (richer gradient → fewer epochs to converge)
#   N_POS_PAIRS / N_NEG_PAIRS 8192 → 16384  (more pair signal per step)
# Diagnostic on the old settings showed val_auroc curve was flat enough
# that these changes shouldn't perturb per-epoch convergence meaningfully;
# expected impact is ~3× faster per epoch + possibly ~10-20% fewer epochs.
BATCH_SIZE = 128
CONN_SUBSET_SIZE = 10240
N_POS_PAIRS = 16384
N_NEG_PAIRS = 16384
HARD_NEGATIVE_FRAC = 0.5
CONN_SPLIT_MODE = "neuron_holdout"  # single 80/20 partition of the earlier Appendix L
                                    # benchmark; the paper's Random/Region/Ball splits are
                                    # set by configs/camera_ready_table2_sweep.py
DIRECTED = True
VARLEN_CHUNK_TOKEN_BUDGET = 12288

# --- Val split + early stopping ---
# val_frac > 0 enables unbiased best.pt selection (by val_auroc) and
# unblocks early stopping. Without this, best.pt is selected by
# test_auroc, which inflates reported test AUROC by ~0.005-0.015
# (test selection bias). VAL_FRAC=0.10 carves 10% of train neurons
# into val (~7% of total under an 80/20 train/test split). Expected
# train-pair tax: ~18% pairs become cross-pairs and are dropped.
VAL_FRAC = 0.10
# Early stopping patience (in eval cycles, = patience * EVAL_EVERY epochs).
# Set from the May 16 diagnostic run on connectoformer_best random seed42:
# max observed eval cycles without val_auroc improvement was 3 over 18
# eval cycles (run reached epoch 748, best val_auroc=0.8818 at ep 725).
# Patience=10 is ~3.3× the observed max — conservative buffer that
# won't false-trigger on the typical 3-eval no-improvement runs we saw,
# but will stop ~200-300 epochs after true convergence.
EARLY_STOP_PATIENCE = 10

# --- Mixed precision ---
# bf16 autocast on CUDA (Tensor Cores) — typically ~1.5-2x H100 speedup
# with no accuracy loss for transformer training. Trainer auto-disables
# for non-CUDA devices so MPS / CPU smoke tests are unaffected.
USE_AMP = True

# --- Eval ---
EVAL_EVERY = 25
FAST_EVAL_EVERY = 25
FULL_EVAL_EVERY = 150
LOG_EVERY = 5
EVAL_N_POS = 2048
EVAL_N_NEG = 2048

# --- Device ---
USE_AMP = True
USE_COMPILE = True
GRADIENT_CHECKPOINTING = False      # off when use_compile=True

# --- W&B ---
# Weights & Biases logging is optional. With WANDB_PROJECT = "" no W&B call
# is made at all (configs/smoke_config.py does this). With a project set,
# the trainer calls wandb.init() inside a try/except: if wandb is not
# installed or init fails, it prints a warning and trains without logging.
# Baselines behave the same way. Set WANDB_MODE=disabled (or offline) in the
# environment to keep the project name but skip network logging.
# WANDB_ENTITY = "" uses the logged-in account's default entity.
WANDB_PROJECT = "connectoformer"
WANDB_RUN_NAME = ""
WANDB_ENTITY = ""
WANDB_GROUP = ""

# --- Reproducibility ---
RANDOM_SEED = 42
