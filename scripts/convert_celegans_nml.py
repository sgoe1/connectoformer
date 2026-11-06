"""Convert C. elegans NeuroML2 morphology files to SWC format.

Parses generatedNeuroML2/*.cell.nml from the OpenWorm CElegansNeuroML repo,
extracts segment trees, and writes one SWC file per neuron plus a
coordinates.csv with soma positions.

Usage:
    python scripts/convert_celegans_nml.py
"""

import os
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

# NeuroML2 namespace
NS = {"nml": "http://www.neuroml.org/schema/neuroml2"}

# Directories
DATA_DIR = Path("data/celegans")
RAW_DIR = DATA_DIR / "raw" / "generatedNeuroML2"
SWC_DIR = DATA_DIR / "swc"
COORD_PATH = DATA_DIR / "coordinates.csv"


def _parse_segments(morphology_elem):
    """Parse <segment> elements from a <morphology> element.

    Returns:
        List of dicts with keys: id, name, parent_id, proximal, distal.
        proximal/distal are (x, y, z, diameter) tuples or None.
    """
    segments = []
    for seg in morphology_elem.findall("nml:segment", NS):
        seg_id = int(seg.get("id"))
        name = seg.get("name", "")

        parent_id = -1
        parent_elem = seg.find("nml:parent", NS)
        if parent_elem is not None:
            parent_id = int(parent_elem.get("segment"))

        proximal = None
        prox_elem = seg.find("nml:proximal", NS)
        if prox_elem is not None:
            proximal = (
                float(prox_elem.get("x")),
                float(prox_elem.get("y")),
                float(prox_elem.get("z")),
                float(prox_elem.get("diameter")),
            )

        distal = None
        dist_elem = seg.find("nml:distal", NS)
        if dist_elem is not None:
            distal = (
                float(dist_elem.get("x")),
                float(dist_elem.get("y")),
                float(dist_elem.get("z")),
                float(dist_elem.get("diameter")),
            )

        segments.append({
            "id": seg_id,
            "name": name,
            "parent_id": parent_id,
            "proximal": proximal,
            "distal": distal,
        })
    return segments


def _parse_segment_groups(morphology_elem):
    """Parse <segmentGroup> elements to map segment IDs to SWC types.

    Returns:
        dict mapping segment_id → SWC type code (1=soma, 2=axon, 3=dendrite).
    """
    seg_to_type = {}

    for group in morphology_elem.findall("nml:segmentGroup", NS):
        group_id = group.get("id", "").lower()

        # Determine SWC type from group name
        if "soma" in group_id:
            swc_type = 1
        elif "axon" in group_id:
            swc_type = 2
        elif "dendrite" in group_id or "dend" in group_id:
            swc_type = 3
        elif "neurite" in group_id:
            swc_type = 5  # undefined/neurite
        else:
            continue

        # Collect member segments (direct + via included sub-groups)
        for member in group.findall("nml:member", NS):
            seg_id = int(member.get("segment"))
            seg_to_type[seg_id] = swc_type

    return seg_to_type


def convert_nml_to_swc(nml_path: Path) -> dict:
    """Convert a single .cell.nml file to SWC data.

    Returns:
        dict with:
            "name": neuron name (str)
            "swc_lines": list of (id, type, x, y, z, radius, parent_id) tuples
            "soma_pos": (x, y, z) soma position
            "n_nodes": int
        None on parse failure.
    """
    try:
        tree = ET.parse(nml_path)
    except ET.ParseError as e:
        print(f"  XML parse error in {nml_path.name}: {e}")
        return None

    root = tree.getroot()
    cell = root.find("nml:cell", NS)
    if cell is None:
        print(f"  No <cell> in {nml_path.name}")
        return None

    neuron_name = cell.get("id", nml_path.stem.replace(".cell", ""))
    morphology = cell.find("nml:morphology", NS)
    if morphology is None:
        print(f"  No <morphology> in {nml_path.name}")
        return None

    segments = _parse_segments(morphology)
    if not segments:
        print(f"  No segments in {nml_path.name}")
        return None

    seg_type_map = _parse_segment_groups(morphology)

    # Build SWC lines: one node per segment using distal point.
    # Root segment uses proximal if available, otherwise distal.
    # SWC IDs are 1-indexed.
    seg_id_to_swc_id = {}
    swc_lines = []

    for i, seg in enumerate(segments):
        swc_id = i + 1  # 1-indexed
        seg_id_to_swc_id[seg["id"]] = swc_id

        # Determine coordinates
        if seg["parent_id"] == -1 and seg["proximal"] is not None:
            # Root: use proximal point
            x, y, z, diam = seg["proximal"]
        elif seg["distal"] is not None:
            x, y, z, diam = seg["distal"]
        elif seg["proximal"] is not None:
            x, y, z, diam = seg["proximal"]
        else:
            print(f"  Segment {seg['id']} in {nml_path.name} has no coordinates")
            return None

        radius = diam / 2.0
        swc_type = seg_type_map.get(seg["id"], 5)  # default: undefined

        # Parent SWC ID
        if seg["parent_id"] == -1:
            parent_swc = -1
        else:
            parent_swc = seg_id_to_swc_id.get(seg["parent_id"], -1)

        swc_lines.append((swc_id, swc_type, x, y, z, radius, parent_swc))

    # Soma position: first segment (root)
    soma_pos = (swc_lines[0][2], swc_lines[0][3], swc_lines[0][4])

    return {
        "name": neuron_name,
        "swc_lines": swc_lines,
        "soma_pos": soma_pos,
        "n_nodes": len(swc_lines),
    }


def write_swc(swc_path: Path, swc_lines: list, neuron_name: str):
    """Write SWC file."""
    with open(swc_path, "w") as f:
        f.write(f"# SWC file converted from NeuroML2: {neuron_name}\n")
        f.write("# id type x y z radius parent\n")
        for line in swc_lines:
            f.write(f"{line[0]} {line[1]} {line[2]:.6f} {line[3]:.6f} "
                    f"{line[4]:.6f} {line[5]:.6f} {line[6]}\n")


def main():
    os.makedirs(SWC_DIR, exist_ok=True)

    nml_files = sorted(RAW_DIR.glob("*.cell.nml"))
    print(f"Found {len(nml_files)} .cell.nml files in {RAW_DIR}")

    results = []
    node_counts = []

    for nml_path in nml_files:
        result = convert_nml_to_swc(nml_path)
        if result is None:
            continue

        # Write SWC
        swc_path = SWC_DIR / f"{result['name']}.swc"
        write_swc(swc_path, result["swc_lines"], result["name"])

        results.append(result)
        node_counts.append(result["n_nodes"])

    # Write coordinates.csv
    with open(COORD_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "x", "y", "z"])
        for r in results:
            writer.writerow([r["name"], r["soma_pos"][0], r["soma_pos"][1],
                             r["soma_pos"][2]])

    # Print stats
    print(f"\nConverted: {len(results)} neurons")
    print(f"Output SWC dir: {SWC_DIR}")
    print(f"Output coords:  {COORD_PATH}")
    if node_counts:
        print(f"Nodes per neuron: min={min(node_counts)}, max={max(node_counts)}, "
              f"mean={sum(node_counts)/len(node_counts):.1f}")


if __name__ == "__main__":
    main()
