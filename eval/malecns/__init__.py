"""Male-CNS (Janelia neuPrint male-cns:v0.9) evaluation utilities.

Mirrors the layout of `eval/celegans/`:
- pipeline.py            : multi-step orchestrator (verify, sanity,
                           zero-shot transfer)
- connectivity_target.py : thin adapter that loads fetched MaleCNS CSVs into
                           FlyWireConnectivityTarget-compatible structures.
- evaluate.py            : zero-shot transfer eval entry point.

The dataset itself is produced by `scripts/fetch_neuprint_dataset.py`
(neuPrint API → FlyWire-style CSVs + SWCs). The default location is
``connectoformer.paths.MALECNS_DATA_DIR`` (``data/malecns_data`` inside the
repository, overridable with ``CONNECTOFORMER_MALECNS_DIR``).
"""
