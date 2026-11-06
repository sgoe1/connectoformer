#!/bin/bash
#
# Uniform AUROC SLURM array runner.
#
# Reads scripts/uniform_auroc_manifest.tsv (built by
# scripts/build_uniform_auroc_manifest.py), one task per line.
# Each task invokes eval/eval_uniform_auroc.py with the right args.
#
# Usage:
#   1. Build the manifest:
#      python scripts/build_uniform_auroc_manifest.py \
#          --groups final_v3=Random,final_spatial_v4=Region,final_ball_v1=Ball \
#          --output scripts/uniform_auroc_manifest.tsv
#   2. Count lines (excluding the header) and submit the array:
#      N=$(grep -cv '^#' scripts/uniform_auroc_manifest.tsv)
#      sbatch --array=1-$N%50 scripts/run_uniform_auroc.slurm
#
# The %50 caps concurrency so we don't overwhelm the queue.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=0:30:00
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=uniform_auroc
#SBATCH --output=slurm_logs/uniform_auroc_%A_%a.out
#SBATCH --error=slurm_logs/uniform_auroc_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

MANIFEST="${MANIFEST:-scripts/uniform_auroc_manifest.tsv}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-1}"

# Pull line N (1-indexed, excluding the comment header).
LINE=$(grep -v '^#' "$MANIFEST" | sed -n "${TASK_ID}p")
if [[ -z "$LINE" ]]; then
  echo "Task $TASK_ID: no line in $MANIFEST. Exiting."
  exit 0
fi

LABEL=$(echo "$LINE" | cut -f1)
SPLIT=$(echo "$LINE" | cut -f2)
CKPT_OR_REF=$(echo "$LINE" | cut -f3)
OUT_JSON=$(echo "$LINE" | cut -f4)
KIND=$(echo "$LINE" | cut -f5)
VALUE=$(echo "$LINE" | cut -f6)

echo "==============================="
echo "Task $TASK_ID: $LABEL [$SPLIT] ($KIND)"
echo "  ckpt_or_ref: $CKPT_OR_REF"
echo "  output:      $OUT_JSON"
echo "==============================="

mkdir -p "$(dirname "$OUT_JSON")"

if [[ "$KIND" == 'checkpoint' ]]; then
    "$PYTHON" -u eval/eval_uniform_auroc.py \
        --checkpoint "$CKPT_OR_REF" \
        --output-json "$OUT_JSON"
elif [[ "$KIND" == 'analytical' ]]; then
    "$PYTHON" -u eval/eval_uniform_auroc.py \
        --analytical "$VALUE" \
        --reference-checkpoint "$CKPT_OR_REF" \
        --output-json "$OUT_JSON"
else
    echo "Unknown kind: $KIND"
    exit 1
fi
