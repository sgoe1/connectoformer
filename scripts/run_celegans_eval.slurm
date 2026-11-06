#!/bin/bash
#
# C. elegans cross-species evaluation runner.
#
# Assumes the canonical Witvliet dataset preparation has already produced the
# data directory (SWCs + connections.csv + coordinates.csv). Does NOT re-run
# data preparation.
#
# Steps:
#   1. Sanity checks (fast, ~30s): SWC stats, naming alignment,
#      connectivity coverage by available skeletons.
#   2. Zero-shot eval: load checkpoint, encode all C. elegans skeletons
#      in faithful mode by default (preserving SWC-derived morpho-summary
#      conditioning), score connectivity AUROC, run probe-transfer curves.
#
# Overridable: CHECKPOINT, DATA_DIR, EVAL_MODE, DISABLE_PROXIMITY_EVAL.
#
#   sbatch scripts/run_celegans_eval.slurm
#   sbatch --export=ALL,CHECKPOINT=results/v29_winner/best.pt scripts/run_celegans_eval.slurm
#   sbatch --export=ALL,EVAL_MODE=pure-token scripts/run_celegans_eval.slurm  # token-only ablation
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --job-name=celegans_eval
#SBATCH --output=slurm_logs/celegans_eval_%j.out
#SBATCH --error=slurm_logs/celegans_eval_%j.err

set -euo pipefail
source "${REPO_DIR:-${SLURM_SUBMIT_DIR:-.}}/scripts/slurm_env.sh"

CHECKPOINT="${CHECKPOINT:-best.pt}"
DATA_DIR="${DATA_DIR:-${CONNECTOFORMER_CELEGANS_DIR:-data/celegans_witvliet}}"
EVAL_MODE="${EVAL_MODE:-faithful}"
DISABLE_PROXIMITY_EVAL="${DISABLE_PROXIMITY_EVAL:-0}"
PROX_ARG=""
if [[ "$DISABLE_PROXIMITY_EVAL" == "1" ]]; then
  PROX_ARG="--disable-proximity-eval"
fi
OUTPUT_DIR="results/${SLURM_JOB_ID}_celegans_eval"

echo '=========================================='
echo 'C. elegans Cross-Species Evaluation'
echo '=========================================='
echo "Checkpoint: $CHECKPOINT"
echo "Data dir:   $DATA_DIR"
echo "Eval mode:  $EVAL_MODE"
echo "Output dir: $OUTPUT_DIR"
echo "Start:      $(date)"
echo ''

# --- Verify prerequisites exist ---
for f in $DATA_DIR/connections.csv $DATA_DIR/coordinates.csv $DATA_DIR/neuron_names.csv; do
    if [ ! -f "$f" ]; then
        echo "ERROR: Required file missing: $f"
        echo "Run python eval/celegans/witvliet_dataset.py first."
        exit 1
    fi
done
if [ ! -d "$DATA_DIR/swc" ] || [ -z "$(ls $DATA_DIR/swc/*.swc 2>/dev/null)" ]; then
    echo "ERROR: No SWC files in $DATA_DIR/swc/"
    exit 1
fi
if [ ! -f "$CHECKPOINT" ]; then
    echo "ERROR: Checkpoint not found: $CHECKPOINT"
    exit 1
fi

# --- Step 1: Sanity checks ---
echo '------------------------------------------'
echo 'Step 1: Sanity checks'
echo '------------------------------------------'
"$PYTHON" -u - <<PYEOF
import os, glob, sys
import numpy as np
import pandas as pd

D = '$DATA_DIR'
print(f'  data dir: {D}')

# 1. SWC stats.
swcs = glob.glob(f'{D}/swc/*.swc')
sizes, bbox_extents = [], []
for p in swcs:
    arr = np.loadtxt(p, comments='#')
    if arr.ndim == 1:
        arr = arr[None]
    sizes.append(len(arr))
    if len(arr) >= 2:
        coords = arr[:, 2:5]
        bbox_extents.append(coords.max(0) - coords.min(0))
sizes = np.array(sizes)
ext = np.array(bbox_extents)
print(f'  SWC files: {len(swcs)}')
print(f'  vertices/SWC: median={int(np.median(sizes))}  min={sizes.min()}  max={sizes.max()}')
print(f'  median bbox extent (nm): {np.median(ext, axis=0).astype(int).tolist()}')

if len(swcs) < 50:
    print(f'  WARNING: only {len(swcs)} SWCs — eval may have low statistical power')

# 2. Naming alignment.
swc_names = {os.path.splitext(os.path.basename(p))[0] for p in swcs}
coords = pd.read_csv(f'{D}/coordinates.csv')
conn = pd.read_csv(f'{D}/connections.csv')
coord_col = 'neuron_name' if 'neuron_name' in coords.columns else coords.columns[0]
coord_names = set(coords[coord_col].astype(str))
overlap = swc_names & coord_names
print(f'  naming alignment: {len(overlap)}/{len(swc_names)} SWCs in coords.csv')
if len(overlap) < 0.95 * len(swc_names):
    print(f'  WARNING: {len(swc_names - coord_names)} SWCs missing from coords.csv')
    print(f'    examples: {list(swc_names - coord_names)[:5]}')

# 3. Connectivity coverage. Two schemas: name-keyed (pre_name/post_name) or
# id-keyed (pre_root_id/post_root_id needs neuron_names.csv lookup).
src_col = next((c for c in ['pre_name', 'src_name', 'src', 'pre'] if c in conn.columns), None)
tgt_col = next((c for c in ['post_name', 'tgt_name', 'tgt', 'post'] if c in conn.columns), None)
src_id_col = next((c for c in ['pre_root_id', 'pre_id', 'src_id'] if c in conn.columns), None)
tgt_id_col = next((c for c in ['post_root_id', 'post_id', 'tgt_id'] if c in conn.columns), None)

if src_col and tgt_col:
    print(f'  connection columns: src={src_col}, tgt={tgt_col}')
    src_match = conn[src_col].astype(str)
    tgt_match = conn[tgt_col].astype(str)
elif src_id_col and tgt_id_col and os.path.exists(f'{D}/neuron_names.csv'):
    print(f'  connection columns: src={src_id_col}, tgt={tgt_id_col} (translating via neuron_names.csv)')
    names_df = pd.read_csv(f'{D}/neuron_names.csv')
    id_to_name = dict(zip(names_df['id'].astype(int), names_df['name'].astype(str)))
    src_match = conn[src_id_col].astype(int).map(id_to_name)
    tgt_match = conn[tgt_id_col].astype(int).map(id_to_name)
else:
    print(f'  WARNING: could not detect src/tgt columns; skipping coverage check')
    print(f'    conn columns: {list(conn.columns)}')
    print('  sanity checks passed.')
    sys.exit(0)

both = (src_match.isin(swc_names)) & (tgt_match.isin(swc_names))
n_both = int(both.sum())
pct = 100.0 * both.mean()
print(f'  edges with both endpoints in SWC set: {n_both}/{len(conn)} ({pct:.1f}%)')
if pct < 50:
    print(f'  ERROR: <50% connectivity coverage — eval will be unreliable')
    sys.exit(2)
elif pct < 90:
    print(f'  WARNING: only {pct:.1f}% connectivity coverage — interpret AUROC carefully')

print('  sanity checks passed.')
PYEOF
echo ''

# --- Step 2: Zero-shot evaluation ---
echo '------------------------------------------'
echo 'Step 2: Zero-shot evaluation'
echo '------------------------------------------'
"$PYTHON" -u eval/celegans/evaluate.py \
    --checkpoint $CHECKPOINT \
    --data-dir $DATA_DIR \
    --output-dir $OUTPUT_DIR \
    --eval-mode $EVAL_MODE \
    $PROX_ARG

echo ''
echo '=========================================='
echo "Output: $OUTPUT_DIR"
echo "Completed: $(date)"
echo '=========================================='
