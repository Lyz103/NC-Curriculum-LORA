#!/usr/bin/env python3
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


def _parse_shot_value(spec: str):
    return int(spec) if spec.isdigit() else spec


def load_summary(path: Path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for row in rows:
        row["best_test_acc"] = float(row["best_test_acc"])
        row["best_test_attitude_acc"] = float(row["best_test_attitude_acc"])
        row["best_epoch"] = int(row["best_epoch"])
        row["final_train_loss"] = float(row["final_train_loss"])
        row["train_shot_key"] = _parse_shot_value(row["train_shot_spec"])
        row["test_shot_key"] = _parse_shot_value(row["test_shot_spec"])
    return rows


def build_group_stats(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row["best_test_acc"])

    ordered_keys = sorted(
        groups,
        key=lambda item: (isinstance(item, str), item if isinstance(item, int) else str(item)),
    )
    return [
        {
            "group": key_item,
            "n": len(groups[key_item]),
            "mean_acc": mean(groups[key_item]),
            "max_acc": max(groups[key_item]),
            "min_acc": min(groups[key_item]),
        }
        for key_item in ordered_keys
    ]


def _shot_sort_key(item):
    return (isinstance(item, str), item if isinstance(item, int) else str(item))


def build_shot_matrix(rows):
    train_vals = sorted({row["train_shot_key"] for row in rows}, key=_shot_sort_key)
    test_vals = sorted({row["test_shot_key"] for row in rows}, key=_shot_sort_key)
    matrix = []
    for train_val in train_vals:
        matrix_row = []
        for test_val in test_vals:
            matches = [
                row["best_test_acc"]
                for row in rows
                if row["train_shot_key"] == train_val and row["test_shot_key"] == test_val
            ]
            matrix_row.append(matches[0] if matches else None)
        matrix.append(matrix_row)
    return train_vals, test_vals, matrix


def write_tsv(path: Path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(rows, out_path: Path):
    train_stats = build_group_stats(rows, "train_shot_key")
    test_stats = build_group_stats(rows, "test_shot_key")
    train_vals, test_vals, matrix = build_shot_matrix(rows)
    epoch_counts = Counter(row["best_epoch"] for row in rows)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    heatmap = ax.imshow(matrix, cmap="YlGnBu", aspect="auto")
    ax.set_title("Best Test Accuracy Heatmap")
    ax.set_xlabel("Test shot")
    ax.set_ylabel("Train shot")
    ax.set_xticks(range(len(test_vals)))
    ax.set_xticklabels(test_vals)
    ax.set_yticks(range(len(train_vals)))
    ax.set_yticklabels(train_vals)
    for i, train_val in enumerate(train_vals):
        for j, test_val in enumerate(test_vals):
            value = matrix[i][j]
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=9)
    fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[0, 1]
    ax.bar(
        [str(item["group"]) for item in train_stats],
        [item["mean_acc"] for item in train_stats],
        color="#3b82f6",
    )
    ax.set_title("Mean Accuracy by Train Shot Spec")
    ax.set_xlabel("Train shot spec")
    ax.set_ylabel("Mean accuracy")
    ax.set_ylim(0.48, 0.512)

    ax = axes[1, 0]
    ax.bar(
        [str(item["group"]) for item in test_stats],
        [item["mean_acc"] for item in test_stats],
        color="#10b981",
    )
    ax.set_title("Mean Accuracy by Test Shot Spec")
    ax.set_xlabel("Test shot spec")
    ax.set_ylabel("Mean accuracy")
    ax.set_ylim(0.48, 0.512)

    ax = axes[1, 1]
    epoch_labels = sorted(epoch_counts)
    ax.bar([str(label) for label in epoch_labels], [epoch_counts[label] for label in epoch_labels], color="#f59e0b")
    ax.set_title("Best Epoch Distribution")
    ax.set_xlabel("Best epoch")
    ax.set_ylabel("Run count")

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_markdown(rows, train_stats, test_stats, top_acc_rows, top_attitude_rows):
    best_acc = top_acc_rows[0]
    best_att = top_attitude_rows[0]
    epoch_counts = Counter(row["best_epoch"] for row in rows)
    diag = []
    off = []
    for row in rows:
        if isinstance(row["train_shot_key"], int) and isinstance(row["test_shot_key"], int):
            if row["train_shot_key"] == row["test_shot_key"]:
                diag.append(row["best_test_acc"])
            else:
                off.append(row["best_test_acc"])

    lines = [
        "# Sweep Analysis: train shot vs test shot",
        "",
        "## Key Findings",
        "",
        f"- Global best accuracy: `{best_acc['best_test_acc']:.6f}` from `{best_acc['run_name']}`.",
        f"- Global best attitude accuracy: `{best_att['best_test_attitude_acc']:.6f}` from `{best_att['run_name']}`.",
        f"- Best mean train-shot setting: `{max(train_stats, key=lambda item: item['mean_acc'])['group']}`.",
        f"- Best mean test-shot setting: `{max(test_stats, key=lambda item: item['mean_acc'])['group']}`.",
        f"- Best epoch counts: `{dict(sorted(epoch_counts.items()))}`.",
        f"- Diagonal fixed/fixed mean accuracy: `{mean(diag):.6f}`.",
        f"- Off-diagonal fixed/fixed mean accuracy: `{mean(off):.6f}`.",
        "",
        "## Interpretation",
        "",
        "- `train=6 shot` is the most stable fixed setting. Moving from 6 to 8 or 10 train shots does not keep improving performance.",
        "- Higher eval shot helps more consistently than higher train shot. Fixed `test=8/10` has the strongest mean accuracy.",
        "- Matching train shot and test shot gives only a small advantage. The main gain comes from how much eval context is available.",
        "- Most runs peak at epoch 1 or 2, so 3 epochs looks slightly too long for this setup.",
        "- These results are for `use_answer_context=true`, so they measure questionnaire completion with few-shot context, not no-shot new-user prediction.",
        "",
        "## Mean Accuracy by Train Shot Spec",
        "",
        "| Train shot spec | Mean acc | Max acc | Min acc | Runs |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for item in train_stats:
        lines.append(
            f"| `{item['group']}` | `{item['mean_acc']:.6f}` | `{item['max_acc']:.6f}` | `{item['min_acc']:.6f}` | `{item['n']}` |"
        )

    lines.extend(
        [
            "",
            "## Mean Accuracy by Test Shot Spec",
            "",
            "| Test shot spec | Mean acc | Max acc | Min acc | Runs |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in test_stats:
        lines.append(
            f"| `{item['group']}` | `{item['mean_acc']:.6f}` | `{item['max_acc']:.6f}` | `{item['min_acc']:.6f}` | `{item['n']}` |"
        )

    lines.extend(
        [
            "",
            "## Top 5 by Accuracy",
            "",
            "| Run | Best acc | Best attitude acc | Best epoch |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in top_acc_rows[:5]:
        lines.append(
            f"| `{row['run_name']}` | `{row['best_test_acc']:.6f}` | `{row['best_test_attitude_acc']:.6f}` | `{row['best_epoch']}` |"
        )

    lines.extend(
        [
            "",
            "## Top 5 by Attitude Accuracy",
            "",
            "| Run | Best acc | Best attitude acc | Best epoch |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in top_attitude_rows[:5]:
        lines.append(
            f"| `{row['run_name']}` | `{row['best_test_acc']:.6f}` | `{row['best_test_attitude_acc']:.6f}` | `{row['best_epoch']}` |"
        )

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Analyze train-shot/test-shot sweep summary")
    parser.add_argument("sweep_dir", help="Sweep directory that contains summary.tsv")
    args = parser.parse_args()

    sweep_dir = Path(args.sweep_dir)
    summary_path = sweep_dir / "summary.tsv"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.tsv not found in {sweep_dir}")

    rows = load_summary(summary_path)
    top_acc_rows = sorted(rows, key=lambda row: row["best_test_acc"], reverse=True)
    top_attitude_rows = sorted(rows, key=lambda row: row["best_test_attitude_acc"], reverse=True)
    train_stats = build_group_stats(rows, "train_shot_key")
    test_stats = build_group_stats(rows, "test_shot_key")

    plot_summary(rows, sweep_dir / "analysis_overview.png")
    write_tsv(sweep_dir / "analysis_train_shot_stats.tsv", train_stats)
    write_tsv(sweep_dir / "analysis_test_shot_stats.tsv", test_stats)
    write_tsv(
        sweep_dir / "analysis_top5_accuracy.tsv",
        [
            {
                "run_name": row["run_name"],
                "best_test_acc": f"{row['best_test_acc']:.6f}",
                "best_test_attitude_acc": f"{row['best_test_attitude_acc']:.6f}",
                "best_epoch": row["best_epoch"],
            }
            for row in top_acc_rows[:5]
        ],
    )

    report = build_markdown(rows, train_stats, test_stats, top_acc_rows, top_attitude_rows)
    (sweep_dir / "analysis_report.md").write_text(report, encoding="utf-8")

    payload = {
        "best_accuracy_run": {
            "run_name": top_acc_rows[0]["run_name"],
            "best_test_acc": top_acc_rows[0]["best_test_acc"],
            "best_test_attitude_acc": top_acc_rows[0]["best_test_attitude_acc"],
            "best_epoch": top_acc_rows[0]["best_epoch"],
        },
        "best_attitude_run": {
            "run_name": top_attitude_rows[0]["run_name"],
            "best_test_acc": top_attitude_rows[0]["best_test_acc"],
            "best_test_attitude_acc": top_attitude_rows[0]["best_test_attitude_acc"],
            "best_epoch": top_attitude_rows[0]["best_epoch"],
        },
        "mean_by_train_shot_spec": train_stats,
        "mean_by_test_shot_spec": test_stats,
    }
    (sweep_dir / "analysis_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote report to {sweep_dir / 'analysis_report.md'}")
    print(f"Wrote figure to {sweep_dir / 'analysis_overview.png'}")


if __name__ == "__main__":
    main()
