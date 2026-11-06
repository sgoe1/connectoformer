"""Process C. elegans connectivity data for evaluation.

Reads herm_full_edgelist.csv, filters to chemical synapses between neurons
with available morphology (SWC files), and writes connections.csv and
neuron_names.csv.

Usage:
    python scripts/prepare_celegans_connectivity.py
"""

import csv
import re
from pathlib import Path

DATA_DIR = Path("data/celegans")
RAW_EDGELIST = DATA_DIR / "raw" / "herm_full_edgelist.csv"
SWC_DIR = DATA_DIR / "swc"
CONN_PATH = DATA_DIR / "connections.csv"
NAMES_PATH = DATA_DIR / "neuron_names.csv"


def _normalize_name(name: str) -> str:
    """Normalize neuron name: strip leading zeros from trailing digits.

    The edgelist uses zero-padded names (AS01, DA01) while the SWC files
    use unpadded names (AS1, DA1). This normalizes both to the unpadded form.
    """
    # Match letters followed by zero-padded digits: AS01 → AS1
    m = re.match(r'^([A-Za-z]+)0*(\d+)$', name)
    if m:
        return m.group(1) + m.group(2)
    return name


def main():
    # 1. Get set of neurons with SWC files
    swc_neurons = set()
    for p in SWC_DIR.glob("*.swc"):
        swc_neurons.add(p.stem)

    print(f"Neurons with SWC files: {len(swc_neurons)}")

    # 2. Load edgelist, filter to chemical synapses
    raw_pairs = []
    n_total = 0
    n_chemical = 0
    n_gap = 0

    with open(RAW_EDGELIST, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_total += 1
            edge_type = row["Type"].strip()
            if edge_type != "chemical":
                n_gap += 1
                continue
            n_chemical += 1

            source = _normalize_name(row["Source"].strip())
            target = _normalize_name(row["Target"].strip())
            weight = int(row["Weight"])
            raw_pairs.append((source, target, weight))

    print(f"Total edges: {n_total} (chemical: {n_chemical}, gap: {n_gap})")

    # 3. Intersect with available neurons
    all_neurons_in_edges = set()
    for src, tgt, _ in raw_pairs:
        all_neurons_in_edges.add(src)
        all_neurons_in_edges.add(tgt)

    available = swc_neurons & all_neurons_in_edges
    missing = all_neurons_in_edges - swc_neurons

    print(f"Neurons in chemical edges: {len(all_neurons_in_edges)}")
    print(f"Neurons with morphology: {len(available)}")
    print(f"Missing morphology (muscles, etc.): {len(missing)}")
    if missing:
        # Show a few examples
        examples = sorted(missing)[:10]
        print(f"  Examples: {', '.join(examples)}")

    # 4. Build name → ID mapping (alphabetical)
    neuron_names = sorted(available)
    name_to_id = {name: i for i, name in enumerate(neuron_names)}

    # 5. Filter pairs to available neurons
    filtered_pairs = []
    for src, tgt, weight in raw_pairs:
        if src in name_to_id and tgt in name_to_id:
            filtered_pairs.append((name_to_id[src], name_to_id[tgt], weight))

    print(f"Filtered chemical pairs: {len(filtered_pairs)}")

    # 6. Write connections.csv
    with open(CONN_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pre_id", "post_id", "syn_count"])
        for pre, post, weight in filtered_pairs:
            writer.writerow([pre, post, weight])

    # 7. Write neuron_names.csv
    with open(NAMES_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "name"])
        for i, name in enumerate(neuron_names):
            writer.writerow([i, name])

    print(f"\nOutput:")
    print(f"  {CONN_PATH}: {len(filtered_pairs)} connections")
    print(f"  {NAMES_PATH}: {len(neuron_names)} neurons")

    # Stats
    n_unique_pairs = len(set((p, t) for p, t, _ in filtered_pairs))
    total_syn = sum(w for _, _, w in filtered_pairs)
    density = n_unique_pairs / (len(neuron_names) ** 2) * 100
    print(f"\nStats:")
    print(f"  Unique directed pairs: {n_unique_pairs}")
    print(f"  Total synapse count: {total_syn}")
    print(f"  Connectivity density: {density:.2f}%")


if __name__ == "__main__":
    main()
