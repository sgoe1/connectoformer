#!/bin/bash
#
# Locked C. elegans rebuttal panel. Keep this separate from the primary
# architecture/arbor validation arrays.
#
# Optional: REPO_DIR (default: submit directory), ARTIFACT_ROOT (root holding
# the historical checkpoints; default REPO_DIR), DATA_DIR, OUTPUT_ROOT.
#
# Example (from the repository root):
#   sbatch scripts/run_neurips_rebuttal_celegans_sweep.slurm
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --array=0-10
#SBATCH --job-name=celegans_rebuttal
#SBATCH --output=slurm_logs/celegans_rebuttal_%A_%a.out
#SBATCH --error=slurm_logs/celegans_rebuttal_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

ARTIFACT_ROOT="${ARTIFACT_ROOT:-$REPO_DIR}"
DATA_DIR="${DATA_DIR:-${CONNECTOFORMER_CELEGANS_DIR:-$ARTIFACT_ROOT/data/celegans_witvliet}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_DIR/results/neurips_rebuttal_celegans_v1}"

"$PYTHON" -u scripts/neurips_rebuttal_celegans_sweep.py \
  --index "$SLURM_ARRAY_TASK_ID" \
  --repo-dir "$REPO_DIR" \
  --artifact-root "$ARTIFACT_ROOT" \
  --data-dir "$DATA_DIR" \
  --output-root "$OUTPUT_ROOT" \
  --device cuda
