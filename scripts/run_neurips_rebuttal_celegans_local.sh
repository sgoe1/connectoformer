#!/bin/bash
# Local (non-Slurm) runner. Run from the repository root or set REPO_DIR;
# PYTHON selects the interpreter (default: python on PATH).
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(pwd)}"
PYTHON="${PYTHON:-python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$REPO_DIR/results/neurips_rebuttal_celegans_v1}"

cd "$REPO_DIR"

for index in $(seq 0 10); do
  "$PYTHON" scripts/neurips_rebuttal_celegans_sweep.py \
    --index "$index" \
    --repo-dir "$REPO_DIR" \
    --output-root "$OUTPUT_ROOT" \
    --device cpu
done

"$PYTHON" scripts/summarize_celegans_rebuttal.py \
  --output-root "$OUTPUT_ROOT"
