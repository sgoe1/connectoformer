"""
Data and output path configuration for Connectoformer.

Dataset roots default to directories inside the repository and can be
redirected with environment variables, so the code runs unchanged on any
machine or cluster:

    CONNECTOFORMER_FLYWIRE_DIR   FlyWire connectome data and caches
                                 (default: <repo>/flywire_data)
    CONNECTOFORMER_MALECNS_DIR   neuPrint male-CNS dataset produced by
                                 scripts/fetch_neuprint_dataset.py
                                 (default: <repo>/data/malecns_data)
    CONNECTOFORMER_CELEGANS_DIR  Witvliet C. elegans dataset produced by
                                 eval/celegans/witvliet_dataset.py
                                 (default: <repo>/data/celegans_witvliet)

Example:
    export CONNECTOFORMER_FLYWIRE_DIR=/data/flywire
"""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# FlyWire data directory (connectome data - not tracked in git)
FLYWIRE_DATA_DIR = Path(
    os.environ.get("CONNECTOFORMER_FLYWIRE_DIR", PROJECT_ROOT / "flywire_data"))

# Male CNS (neuPrint male-cns:v0.9) data directory
MALECNS_DATA_DIR = Path(
    os.environ.get("CONNECTOFORMER_MALECNS_DIR",
                   PROJECT_ROOT / "data" / "malecns_data"))

# C. elegans (Witvliet et al. 2021) data directory
CELEGANS_DATA_DIR = Path(
    os.environ.get("CONNECTOFORMER_CELEGANS_DIR",
                   PROJECT_ROOT / "data" / "celegans_witvliet"))

# Default root for training runs and evaluation outputs
RESULTS_DIR = PROJECT_ROOT / "results"

# FlyWire data files
FLYWIRE_FILES = {
    # Connectivity
    "connections": FLYWIRE_DATA_DIR / "connections_princeton.csv",
    "connections_full": FLYWIRE_DATA_DIR / "connections_princeton_no_threshold.csv",
    "synapses": FLYWIRE_DATA_DIR / "fafb_v783_princeton_synapse_table.csv",

    # Neuron metadata
    "classification": FLYWIRE_DATA_DIR / "classification.csv",
    "cell_types": FLYWIRE_DATA_DIR / "consolidated_cell_types.csv",
    "neurons": FLYWIRE_DATA_DIR / "neurons.csv",

    # Spatial data
    "coordinates": FLYWIRE_DATA_DIR / "coordinates.csv",

    # Other
    "connectivity_tags": FLYWIRE_DATA_DIR / "connectivity_tags.csv",
}
