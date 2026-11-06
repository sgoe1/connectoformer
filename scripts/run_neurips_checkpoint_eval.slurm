#!/bin/bash
#
# Checkpoint-only endpoint repair for confirmatory NeurIPS validation arms.
#
# The array task maps into REPAIR_INDICES and performs no optimization.
#
# Example:
#   REPAIR_INDICES=94:130:138:146 \
#   SWEEP_CONFIG=configs/neurips_validation_sweep.py \
#     sbatch --array=0-3%2 scripts/run_neurips_checkpoint_eval.slurm
#
# REPO_DIR (default: submit directory) must hold the sweep's
# results/_sweep_state/; REPAIR_SCRIPT defaults to
# scripts/eval_neurips_checkpoint.py.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --array=0-3%2
#SBATCH --job-name=val_eval_repair
#SBATCH --output=slurm_logs/val_eval_repair_%A_%a.out
#SBATCH --error=slurm_logs/val_eval_repair_%A_%a.err
#SBATCH --requeue

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

REPAIR_SCRIPT="${REPAIR_SCRIPT:-scripts/eval_neurips_checkpoint.py}"
REPAIR_INDICES="${REPAIR_INDICES:?REPAIR_INDICES must list exact arms once}"
SWEEP_CONFIG="${SWEEP_CONFIG:?SWEEP_CONFIG must identify the exact sweep}"

# Colons survive Slurm's comma-delimited --export syntax. Accept commas too
# for direct shell use.
REPAIR_INDICES="${REPAIR_INDICES//:/,}"
IFS=',' read -r -a INDEX_LIST <<< "${REPAIR_INDICES}"
if [[ "${SLURM_ARRAY_TASK_ID}" -ge "${#INDEX_LIST[@]}" ]]; then
  echo "No repair index for task ${SLURM_ARRAY_TASK_ID}"
  exit 0
fi
ARM_INDEX="${INDEX_LIST[$SLURM_ARRAY_TASK_ID]}"

readarray -t ARM_META < <(
  cd "${REPO_DIR}"
  "$PYTHON" -c "
from scripts.eval_neurips_checkpoint import resolve_sweep_arm
sweep_name, arm_name = resolve_sweep_arm('${SWEEP_CONFIG}', ${ARM_INDEX})
print(sweep_name)
print(arm_name)
"
)
if [[ "${#ARM_META[@]}" -ne 2 ]]; then
  echo "Expected sweep and arm metadata, found ${#ARM_META[@]} lines" >&2
  exit 1
fi
SWEEP_NAME="${ARM_META[0]}"
ARM_NAME="${ARM_META[1]}"
STATE_FILE="${REPO_DIR}/results/_sweep_state/${SWEEP_NAME}/${ARM_NAME}/latest_run_dir.txt"
if [[ ! -f "${STATE_FILE}" ]]; then
  echo "Missing sweep state: ${STATE_FILE}" >&2
  exit 1
fi
RUN_DIR_REL="$(cat "${STATE_FILE}")"
RUN_DIR="${REPO_DIR}/${RUN_DIR_REL}"
CHECKPOINT="${RUN_DIR}/latest.pt"
ARTIFACT="${RUN_DIR}/checkpoint_eval_repair.json"
if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "Missing checkpoint: ${CHECKPOINT}" >&2
  exit 1
fi

echo "Repair arm: ${ARM_INDEX} ${SWEEP_NAME}/${ARM_NAME}"
echo "Repository: ${REPO_DIR}"
echo "Repository HEAD: $(git -C "${REPO_DIR}" rev-parse HEAD)"
echo "Repair script: ${REPAIR_SCRIPT}"
echo "Repair script SHA256: $(sha256sum "${REPAIR_SCRIPT}" | cut -d' ' -f1)"
echo "Checkpoint: ${CHECKPOINT}"
echo "Checkpoint size: $(stat -c '%s' "${CHECKPOINT}")"

export REPO_DIR REPAIR_SCRIPT SWEEP_CONFIG ARM_INDEX RUN_DIR CHECKPOINT ARTIFACT
"$PYTHON" -u "${REPAIR_SCRIPT}" \
  --config configs/base_config.py \
  --sweep-config "${SWEEP_CONFIG}" \
  --arm "${ARM_INDEX}" \
  --output-dir "${RUN_DIR}" \
  --checkpoint "${CHECKPOINT}" \
  --artifact "${ARTIFACT}"
