#!/bin/bash
#
# Build the score-matrix manifest on the cluster that holds the training
# outputs (where the checkpoint paths actually exist and the wandb fallback
# glob can resolve them). W&B entity/project come from WANDB_ENTITY /
# WANDB_PROJECT; checkpoints are looked up under RESULTS_ROOT (default
# <repo>/results).
#
# CPU-only, ~5 min. Writes the TSV inside the repo so a follow-up
# sbatch on scripts/run_score_matrix.slurm can read it.
#
# Usage (defaults handle the standard 3 splits):
#   sbatch scripts/build_score_matrix_manifest.slurm
#
# To override:
#   WANDB_GROUPS="final_v3=Random" \
#       OUTPUT=scripts/score_matrix_manifest_random_only.tsv \
#       sbatch scripts/build_score_matrix_manifest.slurm
#
# (WANDB_GROUPS is named to avoid collision with the bash builtin
# $GROUPS, which holds unix group IDs.)
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --time=0:15:00
#SBATCH --mem=8GB
#SBATCH --job-name=build_score_matrix_manifest
#SBATCH --output=slurm_logs/build_score_matrix_manifest_%j.out
#SBATCH --error=slurm_logs/build_score_matrix_manifest_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

WANDB_GROUPS="${WANDB_GROUPS:-final_v3=Random,final_spatial_v4=Region,final_ball_v1=Ball}"
OUTPUT="${OUTPUT:-scripts/score_matrix_manifest.tsv}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/score_matrix}"
RESULTS_ROOT="${RESULTS_ROOT:-$REPO_DIR/results}"

"$PYTHON" -u scripts/build_score_matrix_manifest.py \
    --groups "$WANDB_GROUPS" \
    --output-root "$OUTPUT_ROOT" \
    --results-root "$RESULTS_ROOT" \
    --output "$OUTPUT" \
    --require-existing-checkpoints

echo
echo 'Manifest summary:'
echo '------------------'
head -1 "$OUTPUT"
echo "$(grep -cv '^#' "$OUTPUT") data rows"
echo
echo 'Submit the score-matrix array next:'
echo "  N=\$(grep -cv '^#' $OUTPUT)"
echo "  sbatch --array=1-\$N%10 scripts/run_score_matrix.slurm"
