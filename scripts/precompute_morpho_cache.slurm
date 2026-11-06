#!/bin/bash
#
# Precompute Connectoformer cache files (SLURM array job).
#
# Training builds any missing cache on first use; this script just builds
# them in parallel ahead of time. Indices 3, 4 and 11 are retired.
#   0: Node sequences F15                     (node-token ablation)
#   1: Branch sequences F15 DFS
#   2: Branch sequences F18 DFS
#   5: FPS positions + synapse pairs + synapse node labels
#   6: Variable-length branch sequences F18 DFS (max 32768)
#   7: Branch sequences F15 BFS
#   8: Branch sequences F18 BFS
#   9: Variable-length branch sequences F18 BFS (max 32768)
#   10: Startup caches (numeric coordinates, weak connections, eval metadata,
#       arbor-overlap voxel cache)
#   12: Morpho features in varlen-sorted order
#   13: Branch-prune robustness caches (varlen DFS+BFS)
#   14: Gap-error robustness caches (varlen DFS+BFS)
#   15: Hierarchical varlen branch caches F18 (DFS+BFS, H16 summary tokens)
#
# Tasks 0-2 and 6-9 are heavy SWC passes (~30-60 min each, 139K files).
# Dependencies: task 5 needs the varlen token caches (6, 9, 15) and task 12
# needs task 9, so run in two stages (the default --array is stage 1).
# Existing caches are skipped.
#
# Optional env vars:
#   PRECOMPUTE_DATASET    -- "flywire" (default) or "malecns".
#   PRECOMPUTE_DATA_DIR   -- override the dataset root. Defaults to
#                            $CONNECTOFORMER_FLYWIRE_DIR for flywire, or
#                            $CONNECTOFORMER_MALECNS_DIR for malecns.
#
# Usage (submit from the repository root):
#   # Stage 1: token caches + startup caches (default array).
#   J=$(sbatch --parsable scripts/precompute_morpho_cache.slurm)
#   # Stage 2: synapse-node labels and summary features.
#   sbatch --dependency=afterok:$J --array=5,12 scripts/precompute_morpho_cache.slurm
#
#   # Minimal set for the headline recipe: stage 1 = 9,10,15, stage 2 = 5,12.
#   # (Task 5 also builds DFS labels; it warns and skips them if task 6 is absent.)
#
#   # Male CNS H16/BFS caches for zero-shot transfer:
#   sbatch --export=ALL,PRECOMPUTE_DATASET=malecns --array=15 \
#       scripts/precompute_morpho_cache.slurm
#
# After all tasks complete, run a sweep:
#   SWEEP_CONFIG=configs/final_models_sweep.py sbatch --array=0-59 \
#       scripts/run_morpho_sweep.slurm
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=3:00:00
#SBATCH --mem=128GB
#SBATCH --job-name=morpho_cache
#SBATCH --array=0-2,6-10,13-15%20
#SBATCH --output=slurm_logs/morpho_cache_%A_%a.out
#SBATCH --error=slurm_logs/morpho_cache_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

DATASET="${PRECOMPUTE_DATASET:-flywire}"
EXTRA_ARGS="--dataset ${DATASET}"
if [ -n "${PRECOMPUTE_DATA_DIR:-}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --data-dir ${PRECOMPUTE_DATA_DIR}"
fi

echo '=========================================='
echo 'Morpho Encoder Cache Precompute'
echo '=========================================='
echo "Job ID: ${SLURM_ARRAY_JOB_ID:-}, Task: ${SLURM_ARRAY_TASK_ID}"
echo "Node: ${SLURM_NODELIST:-$(hostname)}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-}"
echo "Start: $(date)"
echo ''

"$PYTHON" -u scripts/precompute_morpho_cache.py --task ${SLURM_ARRAY_TASK_ID} ${EXTRA_ARGS}

echo ''
echo '=========================================='
echo "Completed: $(date)"
echo '=========================================='
