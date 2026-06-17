#!/usr/bin/env python3
"""Plot the first three EXP3 shot-sweep figures.

Outputs:
  - exp3_fig1_shot_heatmap.pdf/png
  - exp3_fig2_train_shot_mean.pdf/png
  - exp3_fig3_test_shot_mean.pdf/png
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SUMMARY = (
    SCRIPT_DIR.parents[1]
    / "small_EXP"
    / "results"
    / "sweeps"
    / "sftpro_train_test_shots_20260405_102911"
    / "summary.tsv"
)
SHOT_ORDER = ["2", "4", "6", "8", "10", "random"]

OCEAN_COLORS = {
    "sea_foam": "#bfdfd2",
    "deep_teal": "#53999d",
    "ocean_blue": "#4098ac",
    "sky_blue": "#7cc0ce",
    "beach_sand": "#dcc992",
    "sunset_coral": "#ecb66b",
    "coral_reef": "#ec9e59",
    "deep_coral": "#ec8e5a",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 16,
            "font.weight": "bold",
            "axes.titlesize": 24,
            "axes.titleweight": "bold",
            "axes.labelsize": 20,
            "axes.labelweight": "bold",
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def setup_ax(ax, *, add_grid: bool = False) -> None:
    ax.spines["left"].set_color("#000000")
    ax.spines["bottom"].set_color("#000000")
    ax.tick_params(axis="both", colors="#000000", width=0.8)
    if add_grid:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E0E0", linestyle="--", linewidth=0.8, zorder=0)


def load_rows(summary_path: Path) -> list[dict[str, str]]:
    with summary_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for row in rows:
        row["best_test_acc"] = float(row["best_test_acc"])
    return rows


def build_matrix(rows: list[dict[str, str]]) -> np.ndarray:
    lookup = {
        (row["train_shot_spec"], row["test_shot_spec"]): row["best_test_acc"]
        for row in rows
    }
    return np.array(
        [[lookup[(train_shot, test_shot)] for test_shot in SHOT_ORDER] for train_shot in SHOT_ORDER],
        dtype=float,
    )


def build_group_means(rows: list[dict[str, str]], key: str) -> list[float]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row["best_test_acc"])
    return [mean(grouped[shot]) for shot in SHOT_ORDER]


def save_figure(fig, out_base: Path) -> None:
    fig.savefig(out_base.with_suffix(".pdf"), dpi=600, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(matrix: np.ndarray, out_dir: Path) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "ocean_accuracy",
        [
            OCEAN_COLORS["sea_foam"],
            OCEAN_COLORS["sky_blue"],
            OCEAN_COLORS["ocean_blue"],
            OCEAN_COLORS["deep_teal"],
        ],
    )

    fig, ax = plt.subplots(figsize=(8, 6.5))
    setup_ax(ax)
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")

    ax.set_title("Best Test Accuracy Heatmap", pad=14)
    ax.set_xlabel("Test Shot Spec")
    ax.set_ylabel("Train Shot Spec")
    ax.set_xticks(np.arange(len(SHOT_ORDER)))
    ax.set_yticks(np.arange(len(SHOT_ORDER)))
    ax.set_xticklabels(SHOT_ORDER)
    ax.set_yticklabels(SHOT_ORDER)

    ax.set_xticks(np.arange(-0.5, len(SHOT_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(SHOT_ORDER), 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    threshold = (matrix.min() + matrix.max()) / 2
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            color = "#FFFFFF" if value >= threshold else "#000000"
            ax.text(
                col_idx,
                row_idx,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=color,
                fontsize=14,
                fontweight="bold",
            )

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Best Test Accuracy", fontsize=16, fontweight="bold")
    cbar.ax.tick_params(labelsize=14, width=0.8, direction="in")
    for label in cbar.ax.get_yticklabels():
        label.set_fontweight("bold")

    fig.tight_layout()
    save_figure(fig, out_dir / "exp3_fig1_shot_heatmap")


def plot_bar(means: list[float], title: str, xlabel: str, ylabel: str, out_base: Path) -> None:
    colors = [
        OCEAN_COLORS["deep_teal"],
        OCEAN_COLORS["ocean_blue"],
        OCEAN_COLORS["sky_blue"],
        OCEAN_COLORS["beach_sand"],
        OCEAN_COLORS["sunset_coral"],
        OCEAN_COLORS["deep_coral"],
    ]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    setup_ax(ax, add_grid=True)
    bars = ax.bar(
        SHOT_ORDER,
        means,
        color=colors,
        edgecolor="#000000",
        linewidth=0.8,
        zorder=3,
    )

    ax.set_title(title, pad=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.48, 0.512)
    ax.set_yticks(np.arange(0.48, 0.513, 0.008))

    for bar, value in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.0007,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
            color="#000000",
        )

    fig.tight_layout()
    save_figure(fig, out_base)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot EXP3 shot-sweep figures.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="Path to summary.tsv")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR, help="Output directory")
    args = parser.parse_args()

    configure_style()
    rows = load_rows(args.summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plot_heatmap(build_matrix(rows), args.out_dir)
    plot_bar(
        build_group_means(rows, "train_shot_spec"),
        "Mean Accuracy by Train Shot Spec",
        "Train Shot Spec",
        "Mean Accuracy",
        args.out_dir / "exp3_fig2_train_shot_mean",
    )
    plot_bar(
        build_group_means(rows, "test_shot_spec"),
        "Mean Accuracy by Test Shot Spec",
        "Test Shot Spec",
        "Mean Accuracy",
        args.out_dir / "exp3_fig3_test_shot_mean",
    )

    print(f"Wrote figures to {args.out_dir}")


if __name__ == "__main__":
    main()
