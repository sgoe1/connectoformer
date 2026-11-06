#!/bin/bash
#
# Aggregate the two completed male-CNS scoring arms after exact pair checks.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --mem=16GB
#SBATCH --job-name=malecns_sum

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

: "${TRANSFORMER_DIR:?Set TRANSFORMER_DIR}"
: "${MLP_DIR:?Set MLP_DIR}"
: "${SUMMARY_OUTPUT:?Set SUMMARY_OUTPUT}"

echo "Job ID: ${SLURM_JOB_ID:-}"
echo "Repository HEAD: $(git -C "$REPO_DIR" rev-parse HEAD)"
echo "Start: $(date -Is)"

"$PYTHON" -u scripts/neurips_malecns_matched.py summarize \
    --transformer-dir "$TRANSFORMER_DIR" \
    --mlp-dir "$MLP_DIR" \
    --output "$SUMMARY_OUTPUT"

echo "Finish: $(date -Is)"
