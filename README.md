# Connectoformer

Official code for the NeurIPS 2026 paper:

> **Connectoformer: Predicting Synaptic Connectivity from Neuron Morphology**<br>
> Sidharth Goel and Erdem Varol. *Advances in Neural Information Processing Systems (NeurIPS)*, 2026.<br>
> Paper link: coming soon.

Connectoformer predicts whether neuron *a* synapses onto neuron *b* from their skeletons alone. Cell type, lineage, neurotransmitter and graph features are withheld at inference. Each SWC skeleton becomes a breadth-first sequence of branch-segment tokens. A shared bidirectional Transformer encodes each neuron independently. A hybrid scorer then combines whole-neuron compatibility (pooled summary slots) with partner-conditioned branch-to-branch cross-attention. Optional auxiliary losses use training synapses to turn branch-pair scores into a coarse synapse-site ranking.

## Repository layout

```
connectoformer/   Python package: tokenization (data.py), model (model.py),
                  training (trainer.py), baselines, connectivity targets, splits
configs/          Experiment definitions: base_config.py + one sweep file per
                  paper experiment, plus smoke/MaleCNS/C. elegans configs
scripts/          Entry points (training, cache precompute, analyses) and
                  Slurm wrappers (*.slurm) that share scripts/slurm_env.sh
eval/             Evaluation: synapse localization, diagnostics, male CNS
                  (eval/malecns) and C. elegans (eval/celegans) transfer
tests/            Unit tests and a no-data training smoke test
```

## Installation

Requires Python ≥ 3.10 and PyTorch ≥ 2.1. A CUDA GPU is needed for full-brain training. Everything else, including the tests, also runs on CPU.

```bash
git clone https://github.com/sgoe1/connectoformer.git && cd connectoformer
pip install -e ".[dev]"
# Optional extras: wandb (experiment tracking), viz (UMAP plots),
# malecns (neuPrint download), celegans-em (high-resolution C. elegans ingest)
pip install -e ".[wandb,viz,malecns]"
```

Check the install without any data. This trains the headline recipe for 3 epochs on 100 synthetic neurons (about 15 s on CPU):

```bash
pytest
# or run the training script directly:
WANDB_MODE=disabled python scripts/train_morpho_encoder.py \
    --config configs/smoke_config.py --output_dir results/smoke
```

## Data

No data, caches or checkpoints are distributed with this repository. You download the public datasets and build every derived cache with the scripts below.

### FlyWire (FAFB v783)

Download the v783 release from the [FlyWire Codex download portal](https://codex.flywire.ai/api/download) (signing in with a Google account is required). Decompress the `.csv.gz` tables and unpack the healed LOD1 skeleton archive so that each neuron is one `sk_lod1_783_healed/<root_id>.swc` file. Put everything in one directory. That directory defaults to `flywire_data/` inside the repository; you can point elsewhere with `CONNECTOFORMER_FLYWIRE_DIR`. The modeled population is the intersection of `coordinates.csv` and the ≥ 5-synapse connections: 138,584 neurons and 3,732,460 directed connections.

| File | Used for |
|---|---|
| `connections_princeton.csv` | connectivity labels (≥ 5 synapses) |
| `connections_princeton_no_threshold.csv` | weak-connection analyses |
| `fafb_v783_princeton_synapse_table.csv` | synapse locations (auxiliary losses, localization) |
| `classification.csv` | super-class (Region split), hemilineage (Lineage split, In-Type metric) |
| `consolidated_cell_types.csv` | cell types (exact-type diagnostics) |
| `neurons.csv` | neurotransmitter predictions (identity-control baselines) |
| `coordinates.csv` | soma positions (Patch (`spatial_ball`) split, soma-neighborhood negatives) |
| `connectivity_tags.csv` | identity-control baselines |
| `sk_lod1_783_healed/` | one SWC skeleton per neuron, named `<root_id>.swc` |

```bash
export CONNECTOFORMER_FLYWIRE_DIR=/path/to/flywire_data
```

### Derived caches

Training builds any missing cache (tokenized skeletons, synapse-node labels, summary features, arbor-overlap voxels) on first use and stores it next to the data. For the full brain (~139K skeletons) this takes hours, so build the caches up front, in parallel:

```bash
# Locally, all tasks in dependency order:
python scripts/precompute_morpho_cache.py
# On Slurm, in two stages (task 5 and task 12 read caches built in stage 1):
J=$(sbatch --parsable scripts/precompute_morpho_cache.slurm)
sbatch --dependency=afterok:$J --array=5,12 scripts/precompute_morpho_cache.slurm
```

The headline recipe needs only tasks 9, 10 and 15, then 5 and 12. The others are for ablations (0–2, 6–8: node tokens, DFS order, fixed-length sequences) and robustness analyses (13, 14). Run `python scripts/precompute_morpho_cache.py --help` for the full list.

### Transfer datasets

- **Male adult CNS** (neuPrint `male-cns:v0.9`, the version used in the paper; Janelia's project page now links the newer v1.0, so name v0.9 explicitly): `python scripts/fetch_neuprint_dataset.py --dataset male-cns:v0.9 --output-dir data/malecns_data` (needs a neuPrint token, `NEUPRINT_APPLICATION_CREDENTIALS`). Then build its caches with `PRECOMPUTE_DATASET=malecns` (task 15). Default location: `CONNECTOFORMER_MALECNS_DIR`.
- **C. elegans** (Witvliet et al. 2021, Dataset 8): `python eval/celegans/witvliet_dataset.py` downloads the CATMAID skeleton and synapse exports from the [`dwitvliet/nature2021`](https://github.com/dwitvliet/nature2021) repository and writes the dataset (216 neurons, 2,155 directed connections) to `CONNECTOFORMER_CELEGANS_DIR` (default `data/celegans_witvliet`). The paper uses only this source; the optional BossDB high-resolution ingest (`eval/celegans/ingest.py`, `[celegans-em]` extra) is not used for any reported result.

### Dataset licenses

This repository redistributes no data. Each dataset stays under its own terms:

| Dataset | License / terms |
|---|---|
| FlyWire FAFB v783 (Dorkenwald et al. 2024; Schlegel et al. 2024; Princeton synapse table, Yu et al. 2025) | CC BY-NC 4.0, under the FlyWire data guidelines |
| Male adult CNS, `male-cns:v0.9` (Berg et al. 2026) | CC BY 4.0 |
| Witvliet et al. 2021 *C. elegans* data | No license stated by the authors; use for non-commercial research and cite the paper |

## Training

An experiment is a base config (`configs/base_config.py`) plus one *arm* of a sweep file. Each arm is a named set of config overrides: model variant × split × seed × fold. Running a sweep file prints its arms:

```bash
python configs/final_models_sweep.py          # list arms
python scripts/train_morpho_encoder.py \
    --config configs/base_config.py \
    --sweep_config configs/final_models_sweep.py --arm 0 \
    --output_dir results/final_models/arm0
# Ad-hoc overrides: --set epochs=200 hard_negative_frac=0.5
```

On Slurm, `scripts/run_morpho_sweep.slurm` runs one arm per array task. It also handles requeue/resume:

```bash
export CONNECTOFORMER_ENV_SETUP=$HOME/connectoformer_env.sh   # activates your env
SWEEP_CONFIG=configs/final_models_sweep.py sbatch --array=0-59 scripts/run_morpho_sweep.slurm
```

All Slurm wrappers source `scripts/slurm_env.sh`. Submit from the repository root. Add your cluster's `--account`/`--partition` on the `sbatch` command line. `CONNECTOFORMER_ENV_SETUP` should point to a script that activates your Python environment (conda, modules or a container).

Weights & Biases logging is enabled when `WANDB_PROJECT` is set in the config (default `connectoformer`) and `wandb` is installed. Set `WANDB_MODE=disabled` to train without an account.

## Reproducing the paper

The paper's Patch split is `spatial_ball` in the code (30 centers, 75 µm radius; training and validation neurons lie inside the spheres, test neurons outside).

### Main protocol: Tables 1-2 and their appendix tables

The paper's Random / Region / Patch results come from one study, `configs/camera_ready_table2_sweep.py`: 10 recipes × (Random `cv_4fold` 5 seeds × 4 folds + Region `spatial_inverse_bridgeval` 5 seeds + Patch `spatial_ball` 30 centers × 75 µm, 5 seeds) = 300 arms, plus three rule baselines scored on the same panels. Every arm uses `val_frac` 0.1, validation-AUROC checkpoint selection and early-stopping patience 10. Arms run through `scripts/run_camera_ready_study.py`, which adds the frozen evaluation panels, the shared ≤ 2,048-token population, the MLP training loop and the study's numerical policy (BF16 autocast without gradient scaling for Transformers, FP32 MLPs, deterministic algorithms). Transformer arms need a BF16-capable GPU.

```bash
mkdir -p slurm_logs
# 1. Freeze the 30 evaluation panels (arms 0-29 cover each panel once):
STUDY_ROOT=results/camera_ready PREPARE_ONLY=1 sbatch --array=0-29 scripts/run_camera_ready_study.slurm
# 2. Train and score all 300 arms (resubmit the same arm after a preemption; it resumes):
STUDY_ROOT=results/camera_ready sbatch --array=0-299%20 scripts/run_camera_ready_study.slurm
#    (one arm without Slurm: python scripts/run_camera_ready_study.py --root results/camera_ready --arm 0)
# 3. Table 2, complete results, learned overlap, paired effects:
python scripts/aggregate_camera_ready_table2.py --root results/camera_ready
# 4. Table 1 and the Appendix K split figures (needs only step 1):
python scripts/compute_split_stats.py --panels-dir results/camera_ready/panels
python eval/render_split_figures.py --splits-dir results/camera_ready/split_stats/partitions \
    --output-dir results/camera_ready/split_figures
```

### Paper results → configs and commands

W&B group names match `SWEEP_NAME` in each sweep file. Most evaluation scripts take `--checkpoint path/to/best.pt` and `--output-dir`; run any script with `--help` for options.

| Paper result | Config | Command |
|---|---|---|
| **Table 1**: dataset and split statistics | `configs/camera_ready_table2_sweep.py` | `scripts/compute_split_stats.py --panels-dir <study>/panels` (after step 1 above); writes `table1.md` and `split_statistics.csv` |
| **Table 2**: three-split comparison (mean ± SE over five units; Random folds averaged within seed) | `configs/camera_ready_table2_sweep.py` | `scripts/run_camera_ready_study.py` / `.slurm` (300 arms) → `scripts/aggregate_camera_ready_table2.py --root <study>` (`table2.md`) |
| **Appendix C**: complete results, including learned overlap | same study | same `table2.md` (all 13 rows); `--measure ap` for AP |
| **Appendix C**: paired architecture effects (t intervals, Holm across the 7 contrasts per split and endpoint) | same study | same `table2.md` and `summary.json` (`paired_effects`: mean, 95% CI, p, Holm-adjusted p) |
| **Appendix D**: learned overlap vs. fixed prior (learned-overlap table) | same study (`*_learned`, `*_fixed` recipes) | same `table2.md` |
| **Appendix K**: split figures (`split_overview`, `ball_diversity`, `ball_centers_overlay`) | same study | `scripts/compute_split_stats.py` → `eval/render_split_figures.py --splits-dir <study>/split_stats/partitions --output-dir <dir>` |
| **Table 3**: lineage- and shape-cluster-disjoint group transfer, and its paired-effects appendix table | `configs/neurips_group_disjoint_sweep.py` (40 arms: 4 model cells × 2 group definitions × 5 folds) | `SWEEP_CONFIG=configs/neurips_group_disjoint_sweep.py sbatch --array=0-39 scripts/run_morpho_sweep.slurm`; fold endpoints: `scripts/fetch_wandb_run.py --group neurips_group_disjoint_v1`; leakage audit: `scripts/audit_neurips_group_disjoint.py` |
| **Table 4** and the appendix strict-localization table | headline Connectoformer + summary checkpoint (see note below) | `python eval/eval_strict_localization.py --checkpoint <best.pt> --output-dir results/strict_localization` → `python scripts/summarize_strict_localization.py results/strict_localization` |
| **Appendix F.1**: male CNS transfer | `configs/malecns_config.py` | `python -m eval.malecns.pipeline --config configs/malecns_config.py`; matched Connectoformer vs. MLP on identical pairs: `scripts/neurips_malecns_matched.py score …` then `summarize --transformer-dir … --mlp-dir …` (Slurm: `scripts/run_neurips_malecns_matched.slurm`, `run_neurips_malecns_summary.slurm`) |
| **Appendix F.2**: *C. elegans* probes | panels defined in `scripts/neurips_rebuttal_celegans_sweep.py`; single-probe config `configs/celegans_eval_config.py` | repeated five-panel probe: `scripts/neurips_rebuttal_celegans_sweep.py --describe` / `--index N` (`scripts/run_neurips_rebuttal_celegans_sweep.slurm`) → `scripts/summarize_celegans_rebuttal.py`; soft-geometry transfer: `scripts/run_celegans_soft_geometry_transfer.sh`; single probe: `eval/celegans/evaluate.py`; attribution: `scripts/celegans_feature_attribution.py` |
| **Appendix L**: earlier single-partition benchmark | `configs/final_ball_sweep.py` (Patch); other `spatial_inverse` / `neuron_holdout` sweeps are labelled as earlier-protocol in their docstrings | see the note below |

**Notes on the table.**

- *Table 4 checkpoint.* The strict-localization results score one trained model: the headline Connectoformer + summary recipe (`connectoformer_best` in `configs/final_models_sweep.py`), trained on the earlier single 80/20 Random partition (`neuron_holdout`) with seed 1024 (W&B group `final_v3`). No checkpoint is distributed; retraining that recipe with this release selects `best.pt` on validation AUROC instead of the research code's test-AUROC selection, so expect small differences.
- *Appendix L.* These rows come from the earlier benchmark (one Random partition, Region without an out-of-region validation set, test-AUROC selection for Transformers and final-epoch MLPs), trained with the pre-release research code. This release keeps only the corrected validation-based selection, so Appendix L is documented rather than reproduced bit-for-bit. Use the main protocol above for every comparison in the paper body.

### Other appendix analyses

| Paper experiment | Configs / scripts |
|---|---|
| One-knob retrained ablations (node tokens, DFS order, causal mask, no tree PE, …) | `configs/ablation_sweep.py` |
| Fixed-checkpoint endpoint replay | `scripts/eval_neurips_checkpoint.py` |
| Uniform-negative AUROC / population operating point | `scripts/build_uniform_auroc_manifest.py` → `scripts/run_uniform_auroc.slurm` (`eval/eval_uniform_auroc.py`) → `scripts/aggregate_uniform_auroc.py` |
| Learned overlap vs. fixed feasibility prior | `scripts/neurips_beta_tau_ordering.py`, `scripts/aggregate_neurips_paired_inference.py` |
| Shortcut and coordinate diagnostics | `eval/eval_coordinate_frame.py`, `eval/eval_feature_family_masking.py`, `eval/eval_neurips_token_resolution.py`, `scripts/neurips_pairscore_posthoc.py`, `scripts/neurips_exact_type_paired.py`, `scripts/audit_neurips_type_pair_support.py` |
| Score matrices and stratified analyses | `scripts/build_score_matrix_manifest.py` → `scripts/run_score_matrix.slurm` → `eval/aggregate_npz_metrics.py`; `eval/compute_arbor_masked_metrics.py` |
| Candidate-set localization diagnostics (scorer-selected candidates, projection control, contact distances) | `eval/eval_synapse_localization_soft.py`, `eval/eval_neurips_projection_control.py`, `eval/eval_synapse_contact_distances.py`, `scripts/summarize_neurips_localization.py`, `scripts/summarize_neurips_localization_enrichment.py` |
| Morphological robustness | `eval/eval_robustness.py` (caches from precompute tasks 13, 14) |
| Inference cost | `scripts/benchmark_neurips_inference_cost.py` |

Slurm wrappers for the heavier scripts are in `scripts/run_*.slurm`.

## Notes

- **Checkpoints from the research code.** This release was cut from a larger research codebase, and the experimental features no paper experiment used were removed. Checkpoints trained with that code still load: `connectoformer/legacy.py` lists the removed config fields and unused weights, and loading fails with a clear error if a checkpoint actually enabled a removed feature.
- **Determinism.** Splits, negatives and evaluation panels are seeded. GPU kernels (and `torch.compile`, enabled by default on CUDA) can still introduce small run-to-run differences.

## Citation

```bibtex
@inproceedings{goel2026connectoformer,
  title     = {Connectoformer: Predicting Synaptic Connectivity from Neuron Morphology},
  author    = {Goel, Sidharth and Varol, Erdem},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

FlyWire data: please also cite the FlyWire papers (Dorkenwald et al. 2024; Schlegel et al. 2024) as requested on the [Codex download page](https://codex.flywire.ai/api/download).

## License

Code: [MIT](LICENSE).
