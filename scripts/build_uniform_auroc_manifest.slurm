#!/bin/bash
#
# Manifest builder for uniform-AUROC SLURM array. Just queries wandb
# (WANDB_ENTITY / WANDB_PROJECT) and walks RESULTS_ROOT (default
# <repo>/results) to resolve checkpoint paths — no GPU needed,
# minutes of wallclock. The actual array job
# (scripts/run_uniform_auroc.slurm) consumes the TSV this writes.
#
# Usage:
#   sbatch scripts/build_uniform_auroc_manifest.slurm
#
#   # Override the wandb group → split mapping:
#   sbatch --export=ALL,WANDB_GROUPS='final_v3=Random,final_spatial_v4=Region,final_ball_v1=Ball' \
#       scripts/build_uniform_auroc_manifest.slurm
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --time=0:15:00
#SBATCH --mem=8GB
#SBATCH --job-name=uauroc_manifest
#SBATCH --output=slurm_logs/uauroc_manifest_%j.out
#SBATCH --error=slurm_logs/uauroc_manifest_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

WANDB_GROUPS="${WANDB_GROUPS:-final_v3=Random,final_spatial_v4=Region,final_ball_v1=Ball}"
MANIFEST="${MANIFEST:-scripts/uniform_auroc_manifest.tsv}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_DIR/results}"

"$PYTHON" -u scripts/build_uniform_auroc_manifest.py \
    --groups "$WANDB_GROUPS" \
    --output "$MANIFEST" \
    --results-root "$RESULTS_ROOT" \
    --require-existing-checkpoints

echo
echo 'Manifest preview (first 10 lines):'
head -10 "$MANIFEST"
echo
N=$(grep -cv '^#' "$MANIFEST")
echo "Total tasks: $N"
echo
echo 'Now submit the array:'
echo "  sbatch --array=1-$N%50 scripts/run_uniform_auroc.slurm"
