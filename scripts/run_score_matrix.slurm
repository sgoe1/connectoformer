#!/bin/bash
#
# Score-matrix SLURM array runner.
#
# Reads scripts/score_matrix_manifest.tsv (built by
# scripts/build_score_matrix_manifest.py), one task per line. Each task
# invokes eval/render_method_comparison.py to produce one npz that
# bundles all per-seed methods on the same neuron subset. The npz is
# the canonical artifact for downstream local metric computation.
#
# Usage:
#   1. Build the manifest:
#      python scripts/build_score_matrix_manifest.py \
#          --groups final_v3=Random,final_spatial_v4=Region,final_ball_v1=Ball \
#          --output scripts/score_matrix_manifest.tsv
#   2. Count lines (excluding the header) and submit the array:
#      N=$(grep -cv '^#' scripts/score_matrix_manifest.tsv)
#      sbatch --array=1-$N%10 scripts/run_score_matrix.slurm
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=1:30:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=score_matrix
#SBATCH --output=slurm_logs/score_matrix_%A_%a.out
#SBATCH --error=slurm_logs/score_matrix_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

MANIFEST="${MANIFEST:-scripts/score_matrix_manifest.tsv}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-1}"
N_NEURONS="${N_NEURONS:-2000}"
SELECTION_MODE="${SELECTION_MODE:-uniform}"
HARD_MODE="${HARD_MODE:-soma_knn}"
HARD_KNN_K="${HARD_KNN_K:-32}"

LINE=$(grep -v '^#' "$MANIFEST" | sed -n "${TASK_ID}p")
if [[ -z "$LINE" ]]; then
  echo "Task $TASK_ID: no line in $MANIFEST. Exiting."
  exit 0
fi

SPLIT=$(echo "$LINE" | cut -f1)
SEED=$(echo "$LINE" | cut -f2)
NPZ_OUTPUT=$(echo "$LINE" | cut -f3)
REF_CKPT=$(echo "$LINE" | cut -f4)
METHODS=$(echo "$LINE" | cut -f5)

echo "==============================="
echo "Task $TASK_ID: $SPLIT seed=$SEED"
echo "  reference: $REF_CKPT"
echo "  npz:       $NPZ_OUTPUT"
echo "==============================="

# Each task writes into its own work_dir to avoid clobbering when many
# manifest rows share the same target directory. We rename the npz out
# of work_dir at the end and discard the rest.
FINAL_DIR="$(dirname "$NPZ_OUTPUT")"
NPZ_BASENAME="$(basename "$NPZ_OUTPUT" .npz)"
WORK_DIR="${FINAL_DIR}/_work_${NPZ_BASENAME}"
mkdir -p "$FINAL_DIR" "$WORK_DIR"

# Split the ;-separated methods. render_method_comparison expects one
# --method flag with all values after it (nargs='+'), NOT one --method
# per value — argparse with nargs='+' overwrites on repeated flags, so
# multiple --method invocations would silently drop all but the last.
IFS=';' read -ra METHOD_ARR <<< "$METHODS"

"$PYTHON" -u eval/render_method_comparison.py \
    --checkpoint "$REF_CKPT" \
    --output-dir "$WORK_DIR" \
    --n-neurons $N_NEURONS \
    --selection-mode $SELECTION_MODE \
    --hard-mode $HARD_MODE \
    --hard-knn-k $HARD_KNN_K \
    --no-export-panels \
    --no-disagreement-analysis \
    --method "${METHOD_ARR[@]}"

# Promote the produced npz to the manifest-prescribed path, then drop
# the per-task work dir (we don't keep the panel PNGs render_method_
# comparison emits — only the npz is the canonical artifact).
PRODUCED="$WORK_DIR/method_comparison_data.npz"
if [[ -f "$PRODUCED" ]]; then
    mv "$PRODUCED" "$NPZ_OUTPUT"
    echo "Promoted $PRODUCED -> $NPZ_OUTPUT"
    rm -rf "$WORK_DIR"
else
    echo "ERROR: expected $PRODUCED was not produced. Leaving $WORK_DIR for inspection." >&2
    exit 1
fi
