#!/bin/bash
#
# Run one male-CNS scoring arm. Resource requests are supplied at sbatch time:
# the MLP arm is CPU-only; the Connectoformer arm adds one GPU.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --mem=64GB
#SBATCH --job-name=malecns_match

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

: "${MODEL_KIND:?Set MODEL_KIND to mlp or connectoformer}"
: "${CHECKPOINT:?Set CHECKPOINT}"
: "${ELIGIBILITY_CHECKPOINT:?Set ELIGIBILITY_CHECKPOINT}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR}"

# DATA_DIR defaults to MALECNS_DATA_DIR (connectoformer/paths.py).
DATA_DIR_ARGS=()
if [[ -n "${DATA_DIR:-}" ]]; then
    DATA_DIR_ARGS=(--data-dir "$DATA_DIR")
fi

if [[ "$MODEL_KIND" != "connectoformer" && "$MODEL_KIND" != "mlp" ]]; then
    echo "Unknown MODEL_KIND: $MODEL_KIND" >&2
    exit 2
fi

echo "Job ID: ${SLURM_JOB_ID:-}"
echo "Model kind: ${MODEL_KIND}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Eligibility checkpoint: ${ELIGIBILITY_CHECKPOINT}"
echo "Repository: ${REPO_DIR}"
echo "Repository HEAD: $(git -C "$REPO_DIR" rev-parse HEAD)"
echo "Output: ${OUTPUT_DIR}"
echo "Start: $(date -Is)"

"$PYTHON" -u scripts/neurips_malecns_matched.py score \
    --model-kind "$MODEL_KIND" \
    --checkpoint "$CHECKPOINT" \
    --eligibility-checkpoint "$ELIGIBILITY_CHECKPOINT" \
    "${DATA_DIR_ARGS[@]}" \
    --output-dir "$OUTPUT_DIR"

echo "Finish: $(date -Is)"
