#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TRAIN_ORDER = ["none", "persona_only", "fewshot_only", "persona_fewshot"]
EVAL_ORDER = ["none", "persona_only", "fewshot_only", "persona_fewshot"]
SHORT_LABELS = {
    "none": "none",
    "persona_only": "persona",
    "fewshot_only": "fewshot",
    "persona_fewshot": "persona+fewshot",
}


def load_summary(path: Path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for row in rows:
        row["best_test_acc"] = float(row["best_test_acc"])
        row["best_test_attitude_acc"] = float(row["best_test_attitude_acc"])
    return rows


def build_matrix(rows, metric):
    lookup = {(row["train_input_mode"], row["eval_input_mode"]): row for row in rows}
    matrix = np.zeros((len(TRAIN_ORDER), len(EVAL_ORDER)), dtype=float)
    for i, train_mode in enumerate(TRAIN_ORDER):
        for j, eval_mode in enumerate(EVAL_ORDER):
            matrix[i, j] = lookup[(train_mode, eval_mode)][metric]
    return matrix


def annotate(ax, matrix):
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=10,
                color="black",
            )


def add_panel(ax, matrix, title, cmap):
    heatmap = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Eval input mode")
    ax.set_ylabel("Train input mode")
    ax.set_xticks(range(len(EVAL_ORDER)))
    ax.set_xticklabels([SHORT_LABELS[item] for item in EVAL_ORDER], rotation=20, ha="right")
    ax.set_yticks(range(len(TRAIN_ORDER)))
    ax.set_yticklabels([SHORT_LABELS[item] for item in TRAIN_ORDER])
    annotate(ax, matrix)
    return heatmap


def plot_heatmaps(rows, out_path: Path):
    acc_matrix = build_matrix(rows, "best_test_acc")
    attitude_matrix = build_matrix(rows, "best_test_attitude_acc")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle("Causal Input Intervention Sweep", fontsize=15, y=0.98)

    acc_min, acc_max = acc_matrix.min(), acc_matrix.max()
    att_min, att_max = attitude_matrix.min(), attitude_matrix.max()

    heatmap_acc = add_panel(
        axes[0],
        acc_matrix,
        f"Best Test Accuracy\nrange: {acc_min:.3f} - {acc_max:.3f}",
        cmap="YlGnBu",
    )
    heatmap_att = add_panel(
        axes[1],
        attitude_matrix,
        f"Best Test Attitude Accuracy\nrange: {att_min:.3f} - {att_max:.3f}",
        cmap="YlOrBr",
    )

    fig.colorbar(heatmap_acc, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(heatmap_att, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot heatmaps for the causal input sweep summary.")
    parser.add_argument("summary_tsv", type=Path, help="Path to summary.tsv")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output image path. Defaults to <summary_dir>/causal_sweep_heatmap.png",
    )
    args = parser.parse_args()

    out_path = args.out or args.summary_tsv.with_name("causal_sweep_heatmap.png")
    rows = load_summary(args.summary_tsv)
    plot_heatmaps(rows, out_path)
    print(out_path)


if __name__ == "__main__":
    main()
