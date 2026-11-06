#!/bin/bash
#
# CPU-only C. elegans low-capacity and soft-geometry transfer panel.
#
# Required:
#   ARTIFACT_ROOT=<root containing historical checkpoints>
#   SOURCE_RESULT_ROOT=<completed C. elegans v1 result root>
# Optional: REPO_DIR (default: submit directory), DATA_DIR, OUTPUT_ROOT.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=192GB
#SBATCH --job-name=celegans_soft
#SBATCH --output=slurm_logs/celegans_soft_%j.out
#SBATCH --error=slurm_logs/celegans_soft_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

: "${ARTIFACT_ROOT:?ARTIFACT_ROOT must contain the historical checkpoints}"
: "${SOURCE_RESULT_ROOT:?SOURCE_RESULT_ROOT must contain completed v1 embeddings}"

DATA_DIR="${DATA_DIR:-$ARTIFACT_ROOT/data/celegans_witvliet}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_DIR/results/neurips_rebuttal_celegans_soft_geometry_v1}"

mkdir -p "$OUTPUT_ROOT"

N_WORKERS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$N_WORKERS"
export MKL_NUM_THREADS="$N_WORKERS"

"$PYTHON" -u scripts/celegans_soft_geometry_transfer.py \
  --repo-dir "$REPO_DIR" \
  --artifact-root "$ARTIFACT_ROOT" \
  --source-result-root "$SOURCE_RESULT_ROOT" \
  --data-dir "$DATA_DIR" \
  --output-root "$OUTPUT_ROOT" \
  --device cpu \
  --n-workers "$N_WORKERS"
