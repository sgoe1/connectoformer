"""Peters'-rule analysis for the C. elegans connectome.

Generates a two-panel Peters'-rule figure for the C. elegans connectome:
  (a) Connection probability vs. arbor overlap, with the linear Peters'
      rule prediction as a dashed reference.
  (b) Distance vs. overlap colored by connection rate.

C. elegans is small enough (216 neurons → ~46 k directed pairs) to
voxelize every neuron and enumerate every pair in memory. No FlyWire
infrastructure required.

Usage:
    python eval/celegans/plot_peters_rule.py
    python eval/celegans/plot_peters_rule.py \
        --data-dir data/celegans_witvliet \
        --resolution 128
"""

import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def parse_swc(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            rows.append((int(p[0]), float(p[2]), float(p[3]),
                         float(p[4]), int(p[6])))
    if not rows:
        return np.zeros((0, 3)), np.zeros(0, dtype=int)
    id_to_idx = {r[0]: i for i, r in enumerate(rows)}
    pos = np.array([(r[1], r[2], r[3]) for r in rows], dtype=np.float32)
    parents = np.array([id_to_idx.get(r[4], -1) for r in rows], dtype=int)
    return pos, parents


def voxelize_skeleton(pos, parents, bbox_min, voxel_size, R):
    """Rasterize all parent-child segments into a 3D occupancy grid.

    For each edge (parent, child), interpolate intermediate samples at
    voxel-size spacing and mark the corresponding voxels. Returns a
    flat (R*R*R,) bool array; True where this neuron's arbor occupies
    a voxel.
    """
    occ = np.zeros((R, R, R), dtype=bool)
    if len(pos) == 0:
        return occ.ravel()
    for child, parent in enumerate(parents):
        if parent < 0:
            continue
        a = pos[parent]
        b = pos[child]
        n_steps = max(2, int(np.linalg.norm(b - a) / voxel_size) + 2)
        ts = np.linspace(0, 1, n_steps)
        samples = a[None, :] + (b - a)[None, :] * ts[:, None]
        idx = np.floor((samples - bbox_min) / voxel_size).astype(int)
        idx = np.clip(idx, 0, R - 1)
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return occ.ravel()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", default=os.environ.get("CONNECTOFORMER_CELEGANS_DIR", "data/celegans_witvliet"))
    p.add_argument("--output-dir", default=None,
                   help="default: <data-dir>/peters_rule")
    p.add_argument("--resolution", type=int, default=96,
                   help="voxel grid resolution per axis (96 = ~315 nm "
                        "voxels for c. elegans head)")
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--dist-cutoff-um", type=float, default=30.0,
                   help="hexbin restricts to pairs within this distance "
                        "(c. elegans nerve ring is ~30 µm wide)")
    args = p.parse_args()

    output_dir = args.output_dir or os.path.join(args.data_dir, "peters_rule")
    os.makedirs(output_dir, exist_ok=True)

    # ---- Load per-neuron data ----
    swc_paths = sorted(glob.glob(os.path.join(args.data_dir, "swc/*.swc")))
    names = [os.path.splitext(os.path.basename(p))[0] for p in swc_paths]
    name_to_idx = {n: i for i, n in enumerate(names)}
    M = len(names)
    print(f"  loaded {M} SWCs")

    # Soma positions from coordinates.csv (for distance metric).
    soma = np.zeros((M, 3), dtype=np.float64)
    with open(os.path.join(args.data_dir, "coordinates.csv")) as f:
        for row in csv.DictReader(f):
            if row["name"] in name_to_idx:
                soma[name_to_idx[row["name"]]] = (
                    float(row["x"]), float(row["y"]), float(row["z"]))

    # Connectivity edges from connections.csv. Two schemas supported:
    #   - pre_name / post_name columns (used directly)
    #   - pre_root_id / post_root_id columns (translated via neuron_names.csv)
    pos_pairs = set()
    conn_path = os.path.join(args.data_dir, "connections.csv")
    if not os.path.exists(conn_path):
        raise FileNotFoundError(
            f"Required file missing: {conn_path}\n"
            f"This is the canonical pair table from the ingest pipeline. "
            f"Copy it from your hpc data dir.")
    with open(conn_path) as f:
        reader = csv.DictReader(f)
        first = next(reader)
        if "pre_name" in first:
            pre_col, post_col, id_to_name = "pre_name", "post_name", None
        else:
            pre_col = "pre_root_id" if "pre_root_id" in first else "pre_id"
            post_col = "post_root_id" if "post_root_id" in first else "post_id"
            names_path = os.path.join(args.data_dir, "neuron_names.csv")
            if not os.path.exists(names_path):
                raise FileNotFoundError(
                    f"connections.csv uses int ids ({pre_col}/{post_col}) "
                    f"but neuron_names.csv is missing at {names_path}")
            id_to_name = {}
            with open(names_path) as nf:
                for r in csv.DictReader(nf):
                    id_to_name[int(r["id"])] = r["name"]
    with open(conn_path) as f2:
        for r in csv.DictReader(f2):
            pre, post = r[pre_col], r[post_col]
            if id_to_name is not None:
                pre = id_to_name.get(int(pre))
                post = id_to_name.get(int(post))
            if pre in name_to_idx and post in name_to_idx:
                pos_pairs.add((name_to_idx[pre], name_to_idx[post]))
    print(f"  loaded {len(pos_pairs)} directed connections from connections.csv")

    # ---- Build a common voxel grid spanning every SWC ----
    print(f"\nVoxelizing arbors at R={args.resolution} ...")
    all_pos = []
    parsed = []
    for path in swc_paths:
        pos, parents = parse_swc(path)
        parsed.append((pos, parents))
        if len(pos):
            all_pos.append(pos)
    all_pos_cat = np.concatenate(all_pos)
    bbox_min = all_pos_cat.min(0).astype(np.float64)
    bbox_max = all_pos_cat.max(0).astype(np.float64)
    bbox_size = bbox_max - bbox_min
    R = args.resolution
    voxel_size = float(bbox_size.max() / R)
    print(f"  bbox (nm): min={bbox_min.astype(int).tolist()} "
          f"max={bbox_max.astype(int).tolist()}")
    print(f"  voxel size: {voxel_size:.0f} nm")

    # Voxelize each neuron → flat bool array of length R^3.
    occ_per_neuron = np.zeros((M, R * R * R), dtype=bool)
    for i, (pos, parents) in enumerate(parsed):
        occ_per_neuron[i] = voxelize_skeleton(
            pos, parents, bbox_min, voxel_size, R)
    voxel_counts = occ_per_neuron.sum(1)
    print(f"  voxels/neuron: median={int(np.median(voxel_counts))} "
          f"min={voxel_counts.min()} max={voxel_counts.max()}")

    # ---- Enumerate every directed pair, compute overlap + distance ----
    print(f"\nComputing pairwise overlap for {M*(M-1)} directed pairs ...")
    src_idx, tgt_idx, overlap, connected = [], [], [], []
    for i in range(M):
        oi = occ_per_neuron[i]
        for j in range(M):
            if i == j:
                continue
            ov = int(np.logical_and(oi, occ_per_neuron[j]).sum())
            src_idx.append(i)
            tgt_idx.append(j)
            overlap.append(ov)
            connected.append((i, j) in pos_pairs)
    src_idx = np.array(src_idx)
    tgt_idx = np.array(tgt_idx)
    overlap = np.array(overlap, dtype=np.float64)
    connected = np.array(connected, dtype=bool)

    # Normalize overlap to fraction of smaller arbor (so the unit is
    # comparable across pairs of different sizes).
    sm = np.minimum(voxel_counts[src_idx], voxel_counts[tgt_idx]).astype(float)
    sm[sm == 0] = 1.0
    overlap_frac = overlap / sm
    soma_dist_um = np.linalg.norm(
        soma[src_idx] - soma[tgt_idx], axis=1) / 1000.0

    base_rate = float(connected.mean())
    n_overlap = int((overlap > 0).sum())
    print(f"  total pairs: {len(connected)}")
    print(f"  connected pairs: {int(connected.sum())} "
          f"({100*base_rate:.2f}% base rate)")
    print(f"  pairs with non-zero overlap: {n_overlap} "
          f"({100*n_overlap/len(connected):.1f}%)")

    # ---- Figure (a): connection probability vs overlap ----
    fig, ax = plt.subplots(1, 1, figsize=(3.2, 2.2))
    pos_overlap = overlap_frac[overlap_frac > 0]
    if len(pos_overlap):
        max_ov = float(np.percentile(pos_overlap, 99))
    else:
        max_ov = 1.0
    bin_edges = np.linspace(0, max_ov, args.n_bins + 1)
    bin_rates, bin_centers, bin_counts, bin_se = [], [], [], []
    min_count = 30
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (overlap_frac >= lo) & (overlap_frac < hi)
        n = int(mask.sum())
        if n < min_count:
            continue
        rate = float(connected[mask].mean())
        se = float(np.sqrt(rate * (1 - rate) / n))
        bin_rates.append(rate)
        bin_centers.append((lo + hi) / 2)
        bin_counts.append(n)
        bin_se.append(se)
    bin_rates = np.array(bin_rates)
    bin_centers = np.array(bin_centers)
    bin_se = np.array(bin_se)

    if len(bin_centers):
        ax.errorbar(bin_centers, bin_rates, yerr=bin_se,
                    fmt="o-", color="#d94701", markersize=3, linewidth=1.2,
                    capsize=2, capthick=0.5, elinewidth=0.5,
                    label="Observed")
        if len(bin_centers) > 2:
            w = np.array(bin_counts, dtype=float)
            slope = np.sum(w * bin_centers * bin_rates) / np.sum(w * bin_centers**2)
            x_fit = np.linspace(0, bin_centers.max() * 1.05, 100)
            ax.plot(x_fit, slope * x_fit, "--", color="gray", linewidth=1,
                    label="Peters' rule (linear)")
        ax.set_xlabel("Arbor overlap (fraction of smaller arbor)")
        ax.set_ylabel("Connection probability")
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "no overlap bins met threshold",
                transform=ax.transAxes, ha="center", va="center")
    ax.set_title(f"C. elegans  (n={M} neurons, {len(connected)} pairs)")
    fig_a = os.path.join(output_dir, f"peters_rule_celegans_R{R}.png")
    fig.savefig(fig_a)
    plt.close(fig)
    print(f"  wrote {fig_a}")

    # CSV alongside the figure.
    with open(fig_a.replace(".png", ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin_center", "conn_rate", "stderr", "n_pairs"])
        for c, r, se, n in zip(bin_centers, bin_rates, bin_se, bin_counts):
            w.writerow([f"{c:.6f}", f"{r:.6f}", f"{se:.6f}", n])

    # ---- Figure (b): distance vs overlap hexbin colored by conn rate ----
    fig2, ax2 = plt.subplots(1, 1, figsize=(3.5, 2.8))
    close = soma_dist_um < args.dist_cutoff_um
    has_ov = overlap_frac > 0
    keep = close & has_ov
    n_keep = int(keep.sum())
    print(f"\n  hexbin pool: {n_keep} pairs with overlap and "
          f"d < {args.dist_cutoff_um} µm "
          f"({int(connected[keep].sum())} connected, "
          f"rate={connected[keep].mean():.4f})")

    if n_keep > 50:
        hb = ax2.hexbin(
            soma_dist_um[keep], overlap_frac[keep],
            C=connected[keep].astype(float),
            reduce_C_function=np.mean,
            gridsize=20, cmap="YlOrRd",
            mincnt=5,
            linewidths=0.3, edgecolors="white",
        )
        cb = fig2.colorbar(hb, ax=ax2, label="Connection rate", shrink=0.85)
        ax2.set_xlabel("Soma distance (µm)")
        ax2.set_ylabel("Arbor overlap (fraction of smaller arbor)")
        ax2.set_xlim(0, args.dist_cutoff_um)

        # Hot-zone annotation (high overlap, close).
        hot = (soma_dist_um[keep] < args.dist_cutoff_um / 3) & (overlap_frac[keep] > 0.05)
        if hot.sum() > 30:
            hot_rate = float(connected[keep][hot].mean())
            n_hot = int(hot.sum())
            ax2.annotate(
                f"d<{args.dist_cutoff_um/3:.0f}µm, ovlp>0.05:\n"
                f"conn rate = {hot_rate:.1%}\n(n={n_hot:,})",
                xy=(0.97, 0.97), xycoords="axes fraction",
                ha="right", va="top", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.9),
            )
    else:
        ax2.text(0.5, 0.5, "not enough overlapping pairs",
                 transform=ax2.transAxes, ha="center", va="center")
    ax2.set_title(f"C. elegans  hexbin")

    fig_b = os.path.join(output_dir, f"peters_rule_celegans_R{R}_hexbin.png")
    fig2.savefig(fig_b)
    plt.close(fig2)
    print(f"  wrote {fig_b}")

    # CSV with all pairwise data (manageable: ~46K rows).
    csv_path = os.path.join(output_dir, f"peters_rule_celegans_R{R}_pairs.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["src", "tgt", "src_name", "tgt_name",
                    "overlap_voxels", "overlap_frac",
                    "soma_dist_um", "connected"])
        for k in range(len(connected)):
            w.writerow([src_idx[k], tgt_idx[k],
                        names[src_idx[k]], names[tgt_idx[k]],
                        int(overlap[k]), f"{overlap_frac[k]:.6f}",
                        f"{soma_dist_um[k]:.3f}",
                        int(connected[k])])
    print(f"  wrote {csv_path}")


if __name__ == "__main__":
    main()
