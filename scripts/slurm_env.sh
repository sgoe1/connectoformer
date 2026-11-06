#!/bin/bash
# Shared environment for the Slurm job scripts in scripts/*.slurm.
#
# Every job script sources this file right after `set -euo pipefail`:
#
#     source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"
#
# Submit jobs from the repository root (e.g. `sbatch scripts/run_morpho_sweep.slurm`)
# so that SLURM_SUBMIT_DIR points at the checkout, or set REPO_DIR explicitly
# (`sbatch --export=ALL,REPO_DIR=/path/to/connectoformer ...`). Job logs are
# written to slurm_logs/ under the submit directory; create it before the
# first submission (`mkdir -p slurm_logs`), since Slurm opens the log files
# before this script runs.
#
# Variables this file reads:
#   REPO_DIR                  repository checkout (default: submit directory)
#   CONNECTOFORMER_ENV_SETUP  optional shell file sourced to activate your
#                             Python environment (see example below)
#   PYTHON                    Python interpreter to use (default: python)
#
# Example CONNECTOFORMER_ENV_SETUP file (adapt to your cluster):
#
#     # ~/connectoformer_env.sh
#     module load cuda/12.1                  # if your cluster uses modules
#     source ~/miniconda3/etc/profile.d/conda.sh
#     conda activate connectoformer
#
# Then: export CONNECTOFORMER_ENV_SETUP=~/connectoformer_env.sh before sbatch.
# If you run inside a container (e.g. Singularity/Apptainer), wrap the
# sbatch'd script or point PYTHON at a wrapper that execs python in it.
#
# Dataset locations are configured with CONNECTOFORMER_FLYWIRE_DIR,
# CONNECTOFORMER_MALECNS_DIR and CONNECTOFORMER_CELEGANS_DIR
# (see connectoformer/paths.py).

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO_DIR"
mkdir -p slurm_logs
export REPO_DIR

if [ -n "${CONNECTOFORMER_ENV_SETUP:-}" ]; then
    # Activation scripts (conda, modules) often reference unset variables.
    set +u
    # shellcheck disable=SC1090
    source "$CONNECTOFORMER_ENV_SETUP"
    set -u
fi

export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON="${PYTHON:-python}"
