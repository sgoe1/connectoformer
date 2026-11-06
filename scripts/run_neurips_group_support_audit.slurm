#!/bin/bash
#
# CPU-only support audit for the lineage/motif whole-group folds.
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --mem=64GB
#SBATCH --job-name=neurips_group_audit
#SBATCH --output=slurm_logs/neurips_group_audit_%j.out
#SBATCH --error=slurm_logs/neurips_group_audit_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

OUTPUT="${OUTPUT:?OUTPUT must name the support-audit JSON}"

"$PYTHON" -u scripts/audit_neurips_group_disjoint.py --output "$OUTPUT"
