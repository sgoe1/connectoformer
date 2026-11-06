"""Male CNS pipeline config — verification + zero-shot transfer evaluation.

Pulled from the same dataset our `scripts/fetch_neuprint_dataset.py` writes
under `--dataset male-cns:v0.9`. Layout matches FlyWire conventions
(SWCs + connections.csv + coordinates.csv + classification.csv) but with
neuPrint column names (`bodyId_pre/bodyId_post` instead of
`pre_root_id/post_root_id`).

Each step is gated by an `ENABLE_*` flag so you can re-run pieces
independently. The runner reads this file via importlib and skips disabled
steps.

Usage (Slurm, from the repository root):
    sbatch scripts/run_malecns_pipeline.slurm
    sbatch --export=ALL,MALECNS_CONFIG=configs/malecns_config.py \
        scripts/run_malecns_pipeline.slurm

The dataset root defaults to ``connectoformer.paths.MALECNS_DATA_DIR``
(``data/malecns_data``, or ``$CONNECTOFORMER_MALECNS_DIR`` when set). The
pipeline also honours ``MALECNS_DATA_DIR`` as a per-run override.
"""

from connectoformer.paths import MALECNS_DATA_DIR as _MALECNS_DATA_DIR

# ---------------------------------------------------------------------------
# Dataset paths.
# ---------------------------------------------------------------------------
DATA_DIR = str(_MALECNS_DATA_DIR)
SWC_DIR = f"{DATA_DIR}/sk_lod1"
CONNECTIONS_CSV = f"{DATA_DIR}/connections.csv"
COORDINATES_CSV = f"{DATA_DIR}/coordinates.csv"
CLASSIFICATION_CSV = f"{DATA_DIR}/classification.csv"

# ---------------------------------------------------------------------------
# Step toggles. Set ENABLE_* = False to skip a step.
# ---------------------------------------------------------------------------
ENABLE_VERIFY = True            # File inventory, row counts, column schema
ENABLE_SANITY = True            # Distributions, naming alignment, SWC stats
ENABLE_ZERO_SHOT = False        # Load FlyWire ckpt, score male-CNS pairs.
                                # Requires the matching varlen-F18-BFS token cache:
                                #   sbatch --export=ALL,PRECOMPUTE_DATASET=malecns \
                                #       --array=9 scripts/precompute_morpho_cache.slurm
                                # H16 checkpoints need task 15 instead of 9.

# ---------------------------------------------------------------------------
# Connectivity filtering — match FlyWire conventions.
# ---------------------------------------------------------------------------
MIN_SYNAPSES = 5            # ≥ k synapses to count as a positive pair
DIRECTED = True             # Treat (a,b) and (b,a) as distinct

# ---------------------------------------------------------------------------
# Zero-shot eval (only used if ENABLE_ZERO_SHOT = True).
# ---------------------------------------------------------------------------
CHECKPOINT = "best.pt"      # FlyWire-trained Connectoformer checkpoint
EVAL_MODE = "faithful"      # "faithful" preserves morpho-summary cond,
                            # "pure-token" disables it
EVAL_N_POS = 8192           # Pair-eval sample size
EVAL_N_NEG = 8192
HARD_NEGATIVE_FRAC = 0.5

# ---------------------------------------------------------------------------
# Output layout.
# ---------------------------------------------------------------------------
OUTPUT_DIR_TEMPLATE = "results/{job_id}_malecns_pipeline"
