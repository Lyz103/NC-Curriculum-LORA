from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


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
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)

OCEAN_COLORS = {
    "sea_foam": "#bfdfd2",
    "deep_teal": "#53999d",
    "ocean_blue": "#4098ac",
    "sky_blue": "#7cc0ce",
    "beach_sand": "#dcc992",
    "sunset_coral": "#ecb66b",
    "coral_reef": "#ec9e59",
    "deep_coral": "#ec8e5a",
    "grid": "#E0E0E0",
    "black": "#000000",
}

PART_NAME_MAP = {
    "1": "P1 Basic/Growth",
    "2": "P2 Work/Migration",
    "3": "P3 Family/Care",
    "4": "P4 Community/Values",
}

MODEL_LABELS = {
    "gpt-5.4-mini": "GPT-5.4-mini",
    "gemini-3-flash-preview-nothinking": "Gemini-3",
    "qwen2.5-32b-instruct": "Qwen2.5-32B",
    "qwen3-max": "Qwen3-Max",
}

MODEL_ORDER = [
    "gpt-5.4-mini",
    "gemini-3-flash-preview-nothinking",
    "qwen2.5-32b-instruct",
    "qwen3-max",
]


def setup_ax(ax: plt.Axes) -> None:
    ax.spines["left"].set_color(OCEAN_COLORS["black"])
    ax.spines["bottom"].set_color(OCEAN_COLORS["black"])
    ax.tick_params(axis="both", colors=OCEAN_COLORS["black"], width=0.8)
    ax.grid(axis="y", color=OCEAN_COLORS["grid"], linestyle="--", linewidth=0.8, zorder=0)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def collect_model_results(outputs_dir: Path) -> list[dict]:
    zeroshot_dir = outputs_dir / "zeroshot"
    persona_dir = outputs_dir / "persona"
    split_dir = outputs_dir / "split_persona"

    zeroshot_by_model = {}
    for path in zeroshot_dir.glob("*.json"):
        data = load_json(path)
        model = data.get("config", {}).get("model")
        accuracy = data.get("metrics", {}).get("accuracy")
        if model and accuracy is not None:
            zeroshot_by_model[model] = {
                "model": model,
                "subset_code": "EMPTY",
                "subset_label": "Empty set",
                "subset_size": 0,
                "accuracy": float(accuracy),
                "source_path": str(path),
            }

    persona_by_model = {}
    for path in persona_dir.glob("baseline_persona_results_*.json"):
        data = load_json(path)
        model = data.get("config", {}).get("model")
        accuracy = data.get("metrics", {}).get("accuracy")
        if model and accuracy is not None:
            persona_by_model[model] = {
                "model": model,
                "subset_code": "ALL",
                "subset_label": "Full persona",
                "subset_size": 4,
                "accuracy": float(accuracy),
                "source_path": str(path),
            }

    split_rows_by_model = defaultdict(list)
    for path in split_dir.glob("baseline_split_persona_results_*.json"):
        data = load_json(path)
        config = data.get("config", {})
        metrics = data.get("metrics", {})
        model = config.get("model")
        subset_code = str(config.get("subset_code", ""))
        accuracy = metrics.get("accuracy")
        if not model or not subset_code or accuracy is None:
            continue
        split_rows_by_model[model].append(
            {
                "model": model,
                "subset_code": subset_code,
                "subset_label": config.get("subset_label", subset_code),
                "subset_size": len(subset_code),
                "accuracy": float(accuracy),
                "source_path": str(path),
            }
        )

    available_models = [
        model
        for model in MODEL_ORDER
        if model in split_rows_by_model and model in zeroshot_by_model and model in persona_by_model
    ]

    rows = []
    for model in available_models:
        empty_acc = zeroshot_by_model[model]["accuracy"]
        full_acc = persona_by_model[model]["accuracy"]

        model_rows = [zeroshot_by_model[model], *split_rows_by_model[model], persona_by_model[model]]
        for row in model_rows:
            row = dict(row)
            row["delta_vs_empty"] = row["accuracy"] - empty_acc
            row["delta_vs_full"] = row["accuracy"] - full_acc
            rows.append(row)

    return sorted(rows, key=lambda item: (item["model"], item["subset_size"], item["subset_code"]))


def write_summary_csv(rows: list[dict], output_path: Path) -> None:
    fieldnames = [
        "model",
        "subset_code",
        "subset_label",
        "subset_size",
        "accuracy",
        "delta_vs_empty",
        "delta_vs_full",
        "source_path",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_size_stats(model_rows: list[dict]) -> tuple[list[int], list[float], list[float], list[float]]:
    grouped = defaultdict(list)
    for row in model_rows:
        grouped[row["subset_size"]].append(row["accuracy"])

    xs = [0, 1, 2, 3, 4]
    means = [float(np.mean(grouped[size])) for size in xs]
    mins = [float(np.min(grouped[size])) for size in xs]
    maxs = [float(np.max(grouped[size])) for size in xs]
    return xs, means, mins, maxs


def subset_jitter(codes: list[str], center: float) -> list[float]:
    return [center] * len(codes)


def annotation_offsets(rows: list[dict], line_length: int = 22) -> list[int]:
    if not rows:
        return []

    offsets = [0] * len(rows)
    non_empty = [
        (idx, row)
        for idx, row in sorted(enumerate(rows), key=lambda item: (item[1]["accuracy"], item[1]["subset_code"]))
        if row["subset_code"] != "EMPTY"
    ]

    for order, (idx, _) in enumerate(non_empty):
        side = -1 if order % 2 == 0 else 1
        level = order // 2
        offsets[idx] = side * (line_length + level * 6)

    for idx, row in enumerate(rows):
        if row["subset_code"] == "EMPTY":
            offsets[idx] = line_length

    return offsets


def choose_y_tick_step(span: float) -> float:
    if span <= 0.03:
        return 0.005
    if span <= 0.07:
        return 0.01
    if span <= 0.14:
        return 0.02
    return 0.05


def generate_tick_values(start: float, end: float, step: float) -> list[float]:
    tick_start = np.floor(start / step) * step
    tick_end = np.ceil(end / step) * step
    ticks = np.arange(tick_start, tick_end + step * 0.5, step)
    return [float(np.round(tick, 3)) for tick in ticks if start - 1e-9 <= tick <= end + 1e-9]


def format_tick_label(value: float, step: float) -> str:
    return f"{value:.3f}" if step < 0.01 else f"{value:.2f}"


def build_y_scale(model_rows: list[dict]) -> tuple[callable, tuple[float, float], list[float], list[str], bool]:
    accuracies = [row["accuracy"] for row in model_rows]
    raw_min = min(accuracies)
    raw_max = max(accuracies)
    y_pad = max(0.006, (raw_max - raw_min) * 0.12)
    y_min = raw_min - y_pad
    y_max = raw_max + y_pad

    empty_acc = next(row["accuracy"] for row in model_rows if row["subset_size"] == 0)
    dense_values = [row["accuracy"] for row in model_rows if row["subset_size"] >= 1]
    dense_min = min(dense_values)
    dense_max = max(dense_values)
    dense_span = max(dense_max - dense_min, 1e-6)
    dense_pad = max(0.004, dense_span * 0.12)
    dense_floor = dense_min - dense_pad

    gap = dense_floor - empty_acc
    target_gap = max(0.014, dense_span * 0.55)
    use_compression = empty_acc < dense_floor and gap > target_gap
    compression_ratio = target_gap / gap if use_compression else 1.0

    def transform_y(value: float) -> float:
        if not use_compression or value <= empty_acc:
            return value
        if value < dense_floor:
            return empty_acc + (value - empty_acc) * compression_ratio
        compressed_gap = (dense_floor - empty_acc) * compression_ratio
        return empty_acc + compressed_gap + (value - dense_floor)

    dense_step = choose_y_tick_step(dense_span + dense_pad * 2)
    dense_ticks = generate_tick_values(dense_min - dense_pad, dense_max + dense_pad, dense_step)
    tick_values = dense_ticks
    if use_compression:
        tick_values = [float(np.round(empty_acc, 3)), *dense_ticks]
    else:
        full_step = choose_y_tick_step(y_max - y_min)
        tick_values = generate_tick_values(y_min, y_max, full_step)

    deduped_ticks = []
    seen = set()
    for tick in tick_values:
        key = round(tick, 4)
        if y_min - 1e-9 <= tick <= y_max + 1e-9 and key not in seen:
            deduped_ticks.append(tick)
            seen.add(key)

    tick_step = dense_step if use_compression else choose_y_tick_step(y_max - y_min)
    tick_labels = [format_tick_label(tick, tick_step) for tick in deduped_ticks]
    y_limits = (transform_y(y_min), transform_y(y_max))
    return transform_y, y_limits, deduped_ticks, tick_labels, use_compression


def draw_model_layers(
    ax: plt.Axes,
    xs: list[int],
    means: list[float],
    mins: list[float],
    maxs: list[float],
    point_specs: list[tuple[float, dict, int]],
    mean_color: str,
    individual_color: str,
    transform_y,
) -> None:
    y_mins = [transform_y(value) for value in mins]
    y_maxs = [transform_y(value) for value in maxs]
    y_means = [transform_y(value) for value in means]

    ax.fill_between(
        xs,
        y_mins,
        y_maxs,
        color=OCEAN_COLORS["sea_foam"],
        alpha=0.42,
        zorder=1,
    )
    ax.plot(
        xs,
        y_means,
        color=mean_color,
        linewidth=2.4,
        marker="o",
        markersize=10.5,
        markerfacecolor=mean_color,
        markeredgecolor=OCEAN_COLORS["black"],
        zorder=3,
    )

    for x_pos, row, dx in point_specs:
        point_color = mean_color if row["subset_code"] in {"EMPTY", "ALL"} else individual_color
        y_pos = transform_y(row["accuracy"])
        ax.scatter(
            x_pos,
            y_pos,
            s=70 if row["subset_size"] in {0, 4} else 52,
            color=point_color,
            edgecolor=OCEAN_COLORS["black"],
            linewidth=0.9,
            zorder=4,
        )
        ax.annotate(
            row["subset_code"],
            (x_pos, y_pos),
            xytext=(dx, 0),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            va="center",
            fontsize=11,
            color=OCEAN_COLORS["black"],
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "#FFFFFF",
                "edgecolor": "none",
                "alpha": 0.9,
            },
            arrowprops={
                "arrowstyle": "-",
                "linestyle": "--",
                "color": OCEAN_COLORS["black"],
                "linewidth": 0.8,
                "alpha": 0.75,
                "shrinkA": 2,
                "shrinkB": 3,
            },
        )


def plot_single_model(
    model_rows: list[dict],
    model: str,
    output_dir: Path,
) -> None:
    individual_color = OCEAN_COLORS["ocean_blue"]
    mean_color = OCEAN_COLORS["deep_coral"]

    xs, means, mins, maxs = build_size_stats(model_rows)

    grouped = defaultdict(list)
    for row in model_rows:
        grouped[row["subset_size"]].append(row)

    point_specs = []

    for subset_size in [0, 1, 2, 3, 4]:
        size_rows = sorted(grouped[subset_size], key=lambda item: item["subset_code"])
        x_positions = subset_jitter([row["subset_code"] for row in size_rows], subset_size)
        label_offsets = annotation_offsets(size_rows)
        for x_pos, row, dx in zip(x_positions, size_rows, label_offsets):
            point_specs.append((x_pos, row, dx))

    local_acc = [row["accuracy"] for row in model_rows]
    transform_y, y_limits, y_ticks_raw, y_tick_labels, use_compression = build_y_scale(model_rows)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    setup_ax(ax)
    draw_model_layers(ax, xs, means, mins, maxs, point_specs, mean_color, individual_color, transform_y)

    ax.set_ylim(*y_limits)
    ax.set_yticks([transform_y(value) for value in y_ticks_raw])
    ax.set_yticklabels(y_tick_labels)

    ax.set_xlim(-0.35, 4.35)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["0", "1", "2", "3", "4"])

    ax.set_title(f"{MODEL_LABELS.get(model, model)} Persona Accuracy")
    ax.set_xlabel("Persona Blocks Included")
    ax.set_ylabel("Accuracy")

    legend_handles = [
        Patch(facecolor=OCEAN_COLORS["sea_foam"], edgecolor="none", alpha=0.42, label="Range"),
        Line2D(
            [0],
            [0],
            color=mean_color,
            linewidth=2.4,
            marker="o",
            markersize=10.5,
            label="Mean",
        ),
        Line2D(
            [0],
            [0],
            color="none",
            marker="o",
            markerfacecolor=individual_color,
            markeredgecolor=OCEAN_COLORS["black"],
            markersize=6.5,
            label="Subset",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=False,
    )

    fig.tight_layout()

    file_stub = f"fig_persona_acc_impact_{model.replace('.', '_')}"
    pdf_path = output_dir / f"{file_stub}.pdf"
    png_path = output_dir / f"{file_stub}.png"
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot(rows: list[dict], output_dir: Path) -> None:
    models = [model for model in MODEL_ORDER if any(row["model"] == model for row in rows)]

    for model in models:
        model_rows = [row for row in rows if row["model"] == model]
        plot_single_model(model_rows, model, output_dir)


def main() -> None:
    exp_dir = Path(__file__).resolve().parent
    outputs_dir = exp_dir.parent.parent

    rows = collect_model_results(outputs_dir)
    if not rows:
        raise RuntimeError("No aligned zeroshot/persona/split_persona results were found.")

    write_summary_csv(rows, exp_dir / "persona_acc_summary.csv")
    plot(rows, exp_dir)


if __name__ == "__main__":
    main()
