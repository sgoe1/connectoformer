#!/usr/bin/env python3
"""Render the Appendix K split figures from the camera-ready partitions.

Inputs are the ``partitions/*.npz`` files written by
``scripts/compute_split_stats.py`` (rebuilt and checked against the study's
frozen panels). Writes the three figures under the file names the paper
uses: ``split_overview_camera_ready.png`` (Random fold, Region and one Ball
partition), ``ball_diversity_camera_ready.png`` (all five Ball seeds) and
``ball_centers_overlay_camera_ready.png`` (ball centers across seeds).
Train, validation and test neurons are drawn in one fixed shuffled order so
that no partition hides the others.

Usage:
    python eval/render_split_figures.py \\
        --splits-dir results/camera_ready/split_stats/partitions \\
        --output-dir results/camera_ready/split_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

BALL_SEEDS = [42, 137, 256, 512, 1024]
BALL_RADIUS_UM = 75.0
TRAIN, VAL, TEST = 0, 1, 2
STYLE = {  # (color, alpha)
    TRAIN: ("#3b7bb8", 0.35),
    VAL: ("#e39b2d", 0.6),
    TEST: ("#d05959", 0.55),
}
DRAW_SEED = 0  # Points are drawn in one fixed shuffled order (see _plot_panel).


def _load(splits_dir: Path, panel: str) -> dict:
    with np.load(splits_dir / f"{panel}.npz") as data:
        return {"soma_um": data["soma_nm"].astype(np.float64) / 1000.0,
                "label": data["label"], "centers_um": data["centers_nm"] / 1000.0}


def _plot_panel(ax, split, title, *, names=("train", "val", "test"),
                show_centers=False, legend_below=False):
    soma, label = split["soma_um"], split["label"]
    total = len(label)
    # Drawing partitions in sequence lets whichever comes last cover the
    # others; a shuffled single scatter keeps visible area close to each
    # partition's share.
    order = np.random.default_rng(DRAW_SEED).permutation(total)
    rgba = np.array([to_rgba(STYLE[c][0], STYLE[c][1]) for c in (TRAIN, VAL, TEST)])
    ax.scatter(soma[order, 0], soma[order, 1], s=4.5, c=rgba[label[order]],
               edgecolors="none", rasterized=True)
    for code in (TRAIN, VAL, TEST):
        n = int((label == code).sum())
        ax.scatter([], [], s=4.5, c=[rgba[code]],
                   label=f"{names[code]} (n={n:,}, {n / total:.1%})")
    if show_centers:
        centers = split["centers_um"]
        for c in centers:
            ax.add_patch(plt.Circle((c[0], c[1]), BALL_RADIUS_UM, fill=False,
                                    edgecolor="black", linewidth=1.3, alpha=0.6,
                                    linestyle="--", zorder=4))
        ax.scatter(centers[:, 0], centers[:, 1], s=180, c="black", marker="*",
                   edgecolors="white", linewidths=1.4,
                   label=f"patch center (n={len(centers)})", zorder=6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (µm)", fontsize=16)
    ax.set_ylabel("Y (µm)", fontsize=16)
    ax.set_title(title, fontsize=16)
    placement = (dict(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
                 if legend_below else dict(loc="upper right"))
    leg = ax.legend(fontsize=11, frameon=True, markerscale=2.0,
                    handletextpad=0.4, borderpad=0.4, **placement)
    if leg is not None:
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_alpha(0.85)
        leg.get_frame().set_edgecolor("#cccccc")
    ax.tick_params(axis="both", labelsize=13)


def render_overview(splits_dir: Path, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=200)
    _plot_panel(axes[0], _load(splits_dir, "random__seed42__fold0"),
                "Random split\n(4-fold CV, seed=42, fold 0)")
    _plot_panel(axes[1], _load(splits_dir, "region__seed42"),
                "Region split\n(val = bridge, test = optic)",
                names=("train", "val (bridge)", "test (optic)"))
    _plot_panel(axes[2], _load(splits_dir, "ball__seed42"),
                "Patch split\n(seed=42, 30 centers, 75 µm radius)", show_centers=True)
    fig.tight_layout()
    fig.savefig(output_dir / "split_overview_camera_ready.png", bbox_inches="tight")
    plt.close(fig)


def render_ball_diversity(splits_dir: Path, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 11), dpi=200)
    axes_flat = axes.flatten()
    covered, tests = [], []
    for ax, seed in zip(axes_flat, BALL_SEEDS):
        split = _load(splits_dir, f"ball__seed{seed}")
        label = split["label"]
        n_train, n_val, n_test = (int((label == c).sum()) for c in (TRAIN, VAL, TEST))
        covered.append((n_train + n_val) / len(label))
        tests.append(n_test)
        _plot_panel(ax, split,
                    f"Patch seed = {seed}\n({n_train:,} / {n_val:,} / {n_test:,})",
                    show_centers=True, legend_below=True)
    axes_flat[5].set_visible(False)
    fig.suptitle(
        "Patch-split diversity across seeds — each panel is a different stochastic "
        "30-center arrangement (75 µm radius).\nIn-patch (train + val) fraction "
        f"varies {min(covered):.1%}–{max(covered):.1%}; test sets range "
        f"{min(tests):,}–{max(tests):,} neurons.",
        fontsize=15, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(output_dir / "ball_diversity_camera_ready.png", bbox_inches="tight")
    plt.close(fig)


def render_ball_centers_overlay(splits_dir: Path, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6), dpi=200)
    soma = _load(splits_dir, "ball__seed42")["soma_um"]
    ax.scatter(soma[:, 0], soma[:, 1], s=1.4, c="#cccccc", alpha=0.4,
               edgecolors="none", rasterized=True, zorder=1)
    cmap = plt.get_cmap("tab10")
    for i, seed in enumerate(BALL_SEEDS):
        centers = _load(splits_dir, f"ball__seed{seed}")["centers_um"]
        ax.scatter(centers[:, 0], centers[:, 1], s=180, c=[cmap(i)], marker="*",
                   edgecolors="black", linewidths=0.9, label=f"seed = {seed}",
                   zorder=5 + i)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (µm)", fontsize=17)
    ax.set_ylabel("Y (µm)", fontsize=17)
    ax.set_title("Patch-center positions across the 5 seeds (30 centers each)\n"
                 "— partition variance in one view", fontsize=17)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=14,
                    frameon=True, markerscale=1.0, handletextpad=0.4, borderpad=0.4)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_alpha(0.9)
    leg.get_frame().set_edgecolor("#cccccc")
    ax.tick_params(axis="both", labelsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "ball_centers_overlay_camera_ready.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--splits-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # All panels must share one neuron order and soma table.
    reference = np.load(args.splits_dir / "ball__seed42.npz")["neuron_ids"]
    for path in sorted(args.splits_dir.glob("*.npz")):
        if not np.array_equal(np.load(path)["neuron_ids"], reference):
            raise ValueError(f"{path.name} uses a different neuron order")
    render_overview(args.splits_dir, args.output_dir)
    render_ball_diversity(args.splits_dir, args.output_dir)
    render_ball_centers_overlay(args.splits_dir, args.output_dir)
    print(json.dumps(sorted(p.name for p in args.output_dir.glob("*.png"))))


if __name__ == "__main__":
    main()
