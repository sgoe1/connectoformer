"""Build the canonical C. elegans dataset from Witvliet et al. 2021.

Single source of truth: dwitvliet/nature2021 GitHub repo. Skeletons and
synapses are paired by construction (synapses reference skeleton vertex
IDs directly), eliminating any coordinate-frame alignment step.

Outputs (all under --output-dir, default $CONNECTOFORMER_CELEGANS_DIR or
data/celegans_witvliet):
    Dataset{N}_skeletons.json   raw download (cached)
    Dataset{N}_synapses.json    raw download (cached)
    swc/<neuron>.swc            standard 7-col SWC per neuron
    coordinates.csv             name, x, y, z (soma = SWC root)
    neuron_names.csv            id, name (id = sorted index)
    synapse_locations.csv       per-(pre, post) row with vertex-derived position
    connections.csv             aggregated edge counts

Synapse position policy: each polyadic Witvliet synapse (1 pre → N posts)
is expanded to N rows, all sharing the SAME (x, y, z) — the presynaptic
active-zone position from skeleton coords[pre_tid]. This is biologically
accurate (one active zone per polyadic synapse) and avoids spurious
spatial separation between rows of the same physical synapse.

Sources:
    skeletons: https://github.com/dwitvliet/nature2021/data/skeletons/
    synapses:  https://github.com/dwitvliet/nature2021/data/synapses/

Usage:
    python eval/celegans/witvliet_dataset.py
    python eval/celegans/witvliet_dataset.py --dataset 7 \\
        --output-dir data/celegans_witvliet_l4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import urllib.request
from collections import defaultdict


NATURE2021_REVISION = "0646af9d25896ae660f97d462eab2d67282f5625"
SKEL_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/dwitvliet/nature2021/"
    f"{NATURE2021_REVISION}/"
    "data/skeletons/Dataset{dataset}_skeletons.json"
)
SYN_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/dwitvliet/nature2021/"
    f"{NATURE2021_REVISION}/"
    "data/synapses/Dataset{dataset}_synapses.json"
)
EXPECTED_SHA256 = {
    (8, "skeletons"): (
        "660bbca51439287adcc7cf600de0942e8c2f69d40b1bbd2526f299a08ce7487f"
    ),
    (8, "synapses"): (
        "234ff5d5e88d004329898330ad17548afa9cfd66b11c6496d812e1a7798b4282"
    ),
}


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: str, expected_sha256: str | None = None) -> None:
    if os.path.exists(dest):
        print(f"  reading {dest} (cached)")
    else:
        print(f"  downloading {url}")
        urllib.request.urlretrieve(url, dest)
        size_mb = os.path.getsize(dest) / 1e6
        print(f"  saved {dest} ({size_mb:.1f} MB)")
    observed = _sha256_file(dest)
    if expected_sha256 is not None and observed != expected_sha256:
        raise RuntimeError(
            f"SHA-256 mismatch for {dest}: expected {expected_sha256}, "
            f"observed {observed}"
        )
    print(f"  SHA-256 {observed}")


def _has_real_data(neuron) -> bool:
    """Is this a real neuron entry or an empty placeholder?"""
    return bool(neuron.get("coords")) and bool(neuron.get("starts"))


def convert_neuron_to_swc(neuron, default_radius: float = 50.0) -> list:
    """Build SWC rows from a Witvliet neuron entry."""
    coords = neuron["coords"]
    arbor = neuron["arbor"]
    sorted_ids = sorted(int(k) for k in coords.keys())
    wid_to_swc = {wid: i + 1 for i, wid in enumerate(sorted_ids)}
    rows = []
    for wid in sorted_ids:
        pos = coords[str(wid)]
        parent_wid = arbor.get(str(wid))
        parent_swc = -1 if parent_wid is None else wid_to_swc.get(int(parent_wid), -1)
        rows.append((wid_to_swc[wid], 0,
                     float(pos[0]), float(pos[1]), float(pos[2]),
                     default_radius, parent_swc))
    return rows


def write_swc(path: str, name: str, rows: list) -> None:
    with open(path, "w") as f:
        f.write(f"# Witvliet 2021 curated skeleton: {name}\n")
        f.write("# id type x y z radius parent\n")
        for r in rows:
            f.write(f"{r[0]} {r[1]} {r[2]:.2f} {r[3]:.2f} "
                    f"{r[4]:.2f} {r[5]:.2f} {r[6]}\n")


def count_components(rows: list) -> int:
    """Union-find connected-component count for SWC sanity-check."""
    n = len(rows)
    if n == 0:
        return 0
    root = {r[0]: r[0] for r in rows}

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for r in rows:
        if r[6] >= 0 and r[6] in root:
            ri, rp = find(r[0]), find(r[6])
            if ri != rp:
                root[ri] = rp
    return len({find(r[0]) for r in rows})


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", type=int, default=8,
                   help="Witvliet dataset index 1-8 (8 = adult)")
    p.add_argument("--output-dir", default=os.environ.get("CONNECTOFORMER_CELEGANS_DIR", "data/celegans_witvliet"))
    p.add_argument("--default-radius", type=float, default=50.0,
                   help="placeholder per-vertex radius in nm "
                        "(Witvliet JSON has no radius)")
    p.add_argument("--skip-non-neurons", default="Fragment,VNC_frag",
                   help="comma-separated list of skeleton names to drop "
                        "(named entries that are fragments, not real neurons)")
    args = p.parse_args()

    output_dir = args.output_dir
    swc_dir = os.path.join(output_dir, "swc")
    os.makedirs(swc_dir, exist_ok=True)

    # --- Download Witvliet's published JSON files ---
    skel_path = os.path.join(output_dir, f"Dataset{args.dataset}_skeletons.json")
    syn_path_json = os.path.join(output_dir, f"Dataset{args.dataset}_synapses.json")
    _download(
        SKEL_URL_TEMPLATE.format(dataset=args.dataset),
        skel_path,
        EXPECTED_SHA256.get((args.dataset, "skeletons")),
    )
    _download(
        SYN_URL_TEMPLATE.format(dataset=args.dataset),
        syn_path_json,
        EXPECTED_SHA256.get((args.dataset, "synapses")),
    )

    with open(skel_path) as f:
        skeletons = json.load(f)
    with open(syn_path_json) as f:
        synapses = json.load(f)
    print(f"  loaded {len(skeletons)} skeleton entries, {len(synapses)} synapse entries")

    # --- Filter to real neurons we keep in the dataset ---
    drop_set = set(s.strip() for s in args.skip_non_neurons.split(",") if s.strip())
    keep_neurons = sorted(
        name for name, n in skeletons.items()
        if _has_real_data(n) and name not in drop_set
    )
    dropped = drop_set & set(skeletons.keys())
    print(f"  keeping {len(keep_neurons)} neurons "
          f"(dropped {len(skeletons) - len(keep_neurons)}: empty placeholders + "
          f"{sorted(dropped)})")
    keep_set = set(keep_neurons)

    # Canonical name → id mapping for downstream files (sorted alphabetical).
    name_to_id = {name: i for i, name in enumerate(keep_neurons)}

    # --- Write SWCs + collect soma coords for coordinates.csv ---
    print(f"\n  writing {len(keep_neurons)} SWCs to {swc_dir} ...")
    n_multi_component = 0
    multi_component_names = []
    coord_rows = []
    for name in keep_neurons:
        neuron = skeletons[name]
        rows = convert_neuron_to_swc(neuron, args.default_radius)
        write_swc(os.path.join(swc_dir, f"{name}.swc"), name, rows)
        n_components = count_components(rows)
        if n_components > 1:
            n_multi_component += 1
            multi_component_names.append((name, n_components, len(rows)))

        # Soma = first start node (root) by convention.
        starts = neuron.get("starts", [])
        root_wid = str(starts[0]) if starts else None
        if root_wid and root_wid in neuron["coords"]:
            x, y, z = neuron["coords"][root_wid]
        else:
            x, y, z = rows[0][2], rows[0][3], rows[0][4]
        coord_rows.append((name, x, y, z))
    if n_multi_component:
        print(f"  {n_multi_component} neurons have >1 connected component "
              f"(legitimately disconnected projections cut by volume edges):")
        for name, nc, nv in sorted(multi_component_names,
                                    key=lambda t: -t[1])[:5]:
            print(f"    {name}  components={nc}  vertices={nv}")
    else:
        print(f"  all SWCs are single connected trees")

    # --- coordinates.csv ---
    coord_path = os.path.join(output_dir, "coordinates.csv")
    with open(coord_path, "w") as f:
        f.write("name,x,y,z\n")
        for name, x, y, z in coord_rows:
            f.write(f"{name},{x:.2f},{y:.2f},{z:.2f}\n")
    print(f"  wrote {len(coord_rows)} soma coords -> {coord_path}")

    # --- neuron_names.csv ---
    names_path = os.path.join(output_dir, "neuron_names.csv")
    with open(names_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "name"])
        for name, idx in name_to_id.items():
            w.writerow([idx, name])
    print(f"  wrote {len(name_to_id)} neuron-name entries -> {names_path}")

    # --- Expand polyadic synapses to dyadic rows in synapse_locations.csv ---
    # Each Witvliet synapse entry: 1 pre -> N post. Each pre site has ONE
    # active zone (anatomically a single point on the presynaptic neuron),
    # so all N rows for one polyadic synapse share coords[pre_tid].
    print(f"\n  expanding {len(synapses)} polyadic synapses to dyadic rows ...")
    syn_rows = []
    n_dropped_pre = 0
    n_dropped_post = 0
    n_dropped_self = 0
    for s in synapses:
        pre = s["pre"]
        if pre not in keep_set:
            n_dropped_pre += 1
            continue
        pre_tid = str(s["pre_tid"])
        if pre_tid not in skeletons[pre]["coords"]:
            n_dropped_pre += 1
            continue
        x, y, z = skeletons[pre]["coords"][pre_tid]
        catmaid_id = s.get("catmaid_id", -1)
        post_list = s["post"]
        post_tids = s["post_tid"]
        post_weights = s.get("post_weights", [1.0 / len(post_list)] * len(post_list))
        size = s.get("size", 0.0)
        for post, post_tid, weight in zip(post_list, post_tids, post_weights):
            if post == pre:
                n_dropped_self += 1
                continue
            if post not in keep_set:
                n_dropped_post += 1
                continue
            syn_rows.append({
                "syn_id": catmaid_id,
                "pre_name": pre,
                "post_name": post,
                "pre_id": name_to_id[pre],
                "post_id": name_to_id[post],
                "pre_tid": pre_tid,
                "post_tid": post_tid,
                "post_weight": weight,
                "size": size,
                "x_nm": x, "y_nm": y, "z_nm": z,
            })
    print(f"    dropped {n_dropped_pre} entries (pre neuron not in keep set / no vertex)")
    print(f"    dropped {n_dropped_post} dyadic edges (post neuron not in keep set)")
    print(f"    dropped {n_dropped_self} self-connections")
    print(f"    wrote {len(syn_rows)} dyadic synapse rows")

    syn_csv_path = os.path.join(output_dir, "synapse_locations.csv")
    with open(syn_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["syn_id", "pre_name", "post_name", "pre_id", "post_id",
                    "pre_tid", "post_tid", "post_weight", "size",
                    "x_nm", "y_nm", "z_nm"])
        for r in syn_rows:
            w.writerow([r["syn_id"], r["pre_name"], r["post_name"],
                        r["pre_id"], r["post_id"],
                        r["pre_tid"], r["post_tid"],
                        f"{r['post_weight']:.6f}", f"{r['size']:.2f}",
                        f"{r['x_nm']:.2f}", f"{r['y_nm']:.2f}", f"{r['z_nm']:.2f}"])
    print(f"  wrote -> {syn_csv_path}")

    # --- Aggregate to connections.csv ---
    pair_counts = defaultdict(int)
    pair_weight_sum = defaultdict(float)
    for r in syn_rows:
        key = (r["pre_id"], r["post_id"])
        pair_counts[key] += 1
        pair_weight_sum[key] += r["post_weight"]
    conn_path = os.path.join(output_dir, "connections.csv")
    with open(conn_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pre_root_id", "post_root_id", "syn_count", "weighted_syn_count"])
        for (pre, post), count in sorted(pair_counts.items()):
            w.writerow([pre, post, count, f"{pair_weight_sum[(pre, post)]:.4f}"])
    print(f"  wrote {len(pair_counts)} directed edges -> {conn_path}")

    # --- Summary ---
    print(f"\n=========================================================")
    print(f"  Witvliet Dataset {args.dataset} -> {output_dir}/")
    print(f"  Neurons:     {len(keep_neurons)}")
    print(f"  Synapses:    {len(syn_rows)} dyadic rows from {len(synapses)} polyadic")
    print(f"  Connections: {len(pair_counts)}")
    print(f"=========================================================")


if __name__ == "__main__":
    main()
