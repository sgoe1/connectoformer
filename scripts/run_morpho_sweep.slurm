#!/bin/bash
#
# Unified morphology encoder sweep runner.
#
# Reads SWEEP_CONFIG, BASE_CONFIG, SWEEP_NAME from the sweep file. The
# sweep file's SWEEP list is constructed at import time and may be filtered
# by env vars (MODELS / SPLITS / SEEDS for the matrix sweeps; ARMS for the
# experimental sweep) — see each sweep file's docstring.
#
# Resume on preemption: SLURM_RESTART_COUNT > 0 auto-sets RESUME=1.
# Manual resume: pass RESUME=1 in the submit env.
#
# Usage:
#   # Default (final headline models, all 45 arms):
#   sbatch --array=0-44 scripts/run_morpho_sweep.slurm
#
#   # Filtered slice (5 arms = best Connectoformer × random × 5 seeds):
#   MODELS=connectoformer_best SPLITS=random \
#       SWEEP_CONFIG=configs/final_models_sweep.py \
#       sbatch --array=0-4 scripts/run_morpho_sweep.slurm
#
#   # Final baselines (105 arms):
#   SWEEP_CONFIG=configs/final_baselines_sweep.py \
#       sbatch --array=0-104%10 scripts/run_morpho_sweep.slurm
#
#   # Your own sweep file (defines SWEEP, and optionally SWEEP_NAME and
#   # BASE_CONFIG; see configs/final_models_sweep.py for the format):
#   SWEEP_CONFIG=path/to/my_sweep.py \
#       sbatch --array=0-1 scripts/run_morpho_sweep.slurm
#
# Preview the arm count before submitting:
#   MODELS=connectoformer_best python configs/final_models_sweep.py
#
# Submit from the repository root (or set REPO_DIR); see scripts/slurm_env.sh
# for environment setup (CONNECTOFORMER_ENV_SETUP, PYTHON) and data paths.
# Outputs go to results/<array_job_id>_<sweep_name>/<arm_name>/ in the repo.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
# Transformer validation arms commonly require 14-24 GPU-hours. A 24-hour
# allocation avoids a guaranteed timeout/resume cycle for near-cap runs.
#SBATCH --time=24:00:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
#SBATCH --array=0-6%7
# v20: 7 arms including hybrid-dense variants; override --array as needed.
#SBATCH --job-name=morpho_sweep
#SBATCH --output=slurm_logs/morpho_sweep_%A_%a.out
#SBATCH --error=slurm_logs/morpho_sweep_%A_%a.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

# Default sweep config — override via environment variable.
SWEEP_CONFIG="${SWEEP_CONFIG:-configs/final_models_sweep.py}"

# Auto-resume on preemption requeue.
if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
    export RESUME=1
    echo "*** Requeued job (restart #${SLURM_RESTART_COUNT}), resuming from checkpoint ***"
fi

# Read sweep size and skip out-of-range array tasks cleanly.
N_ARMS=$("$PYTHON" -c "
import importlib.util
spec = importlib.util.spec_from_file_location('sc', '$SWEEP_CONFIG')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(len(mod.SWEEP))
")
if [ "$SLURM_ARRAY_TASK_ID" -ge "$N_ARMS" ]; then
    echo "Skipping task $SLURM_ARRAY_TASK_ID: sweep only has $N_ARMS arms"
    exit 0
fi

# Read arm name, sweep name, and base config from sweep file.
ARM_NAME=$("$PYTHON" -c "
import importlib.util
spec = importlib.util.spec_from_file_location('sc', '$SWEEP_CONFIG')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(mod.SWEEP[$SLURM_ARRAY_TASK_ID]['name'])
")
SWEEP_NAME=$("$PYTHON" -c "
import importlib.util
spec = importlib.util.spec_from_file_location('sc', '$SWEEP_CONFIG')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(getattr(mod, 'SWEEP_NAME', 'sweep'))
")
BASE_CONFIG=$("$PYTHON" -c "
import importlib.util
spec = importlib.util.spec_from_file_location('sc', '$SWEEP_CONFIG')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(getattr(mod, 'BASE_CONFIG', 'configs/base_config.py'))
")

GIT_BRANCH=$(git branch --show-current 2>/dev/null || echo unknown)
GIT_HEAD=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
GIT_ORIGIN_MAIN=$(git rev-parse --short origin/main 2>/dev/null || echo unavailable)

STATE_DIR="results/_sweep_state/${SWEEP_NAME}/${ARM_NAME}"
JOB_STATE_FILE="${STATE_DIR}/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt"
LAST_RUN_FILE="${STATE_DIR}/latest_run_dir.txt"
mkdir -p "${STATE_DIR}"

if [ -f "${JOB_STATE_FILE}" ]; then
    OUTPUT_DIR=$(cat "${JOB_STATE_FILE}")
    OUTPUT_REASON="job-state"
elif [ -n "${RESUME:-}" ] && [ -f "${LAST_RUN_FILE}" ]; then
    OUTPUT_DIR=$(cat "${LAST_RUN_FILE}")
    OUTPUT_REASON="resume-latest"
else
    OUTPUT_DIR="results/${SLURM_ARRAY_JOB_ID}_${SWEEP_NAME}/${ARM_NAME}"
    OUTPUT_REASON="fresh"
fi

printf '%s\n' "${OUTPUT_DIR}" > "${JOB_STATE_FILE}"
printf '%s\n' "${OUTPUT_DIR}" > "${LAST_RUN_FILE}"

echo '=========================================='
echo "Morpho Sweep — Arm $SLURM_ARRAY_TASK_ID: $ARM_NAME"
echo '=========================================='
echo "Job ID: $SLURM_ARRAY_JOB_ID, Task: $SLURM_ARRAY_TASK_ID"
echo "Node: ${SLURM_NODELIST:-$(hostname)}"
echo "Sweep: $SWEEP_CONFIG"
echo "Repository: $REPO_DIR"
echo "Base config: $BASE_CONFIG"
echo "Git branch: $GIT_BRANCH"
echo "Git HEAD: $GIT_HEAD"
echo "Git origin/main: $GIT_ORIGIN_MAIN"
echo "PYTORCH_CUDA_ALLOC_CONF: $PYTORCH_CUDA_ALLOC_CONF"
echo "Output: $OUTPUT_DIR"
echo "Output selection: $OUTPUT_REASON"
echo "Start: $(date)"
echo ''

"$PYTHON" -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
echo ''

# --- Train ---
"$PYTHON" -u scripts/train_morpho_encoder.py \
  --config $BASE_CONFIG \
  --sweep_config $SWEEP_CONFIG \
  --arm $SLURM_ARRAY_TASK_ID \
  --output_dir $OUTPUT_DIR \
  ${RESUME:+--resume}

if [ ! -f "$OUTPUT_DIR/best.pt" ]; then
    echo "Training finished without writing $OUTPUT_DIR/best.pt"
    exit 1
fi

echo ''
echo '=========================================='
echo "Completed: $(date)"
echo '=========================================='
