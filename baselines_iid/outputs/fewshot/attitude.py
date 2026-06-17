#!/usr/bin/env python3
"""
Compute "attitude accuracy" from baseline result JSON files.

Rule:
- For questions with at least 5 options:
  - the first two options {0, 1} are treated as one attitude bucket
  - the last two options {n-2, n-1} are treated as one attitude bucket
  - middle options still require exact match
- For questions with fewer than 5 options:
  - exact match only

Examples for 5-option questions:
- gold=0 or 1: pred in {0, 1} counts as correct
- gold=3 or 4: pred in {3, 4} counts as correct
- gold=2: pred must be exactly 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GLOB = "*.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "attitude_results.json"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_question_num_options(question_file: Path) -> Dict[str, int]:
    questions = load_json(question_file)
    return {
        question["question_id"]: len(question["question_options"])
        for question in questions
    }


def is_attitude_match(
    label: int,
    pred: int,
    num_options: int,
    grouped_min_options: int = 5,
    edge_group_size: int = 2,
) -> bool:
    if label == pred:
        return True

    if num_options < grouped_min_options:
        return False

    if edge_group_size <= 0 or num_options < edge_group_size * 2:
        return False

    first_group = set(range(edge_group_size))
    last_group = set(range(num_options - edge_group_size, num_options))

    if label in first_group and pred in first_group:
        return True
    if label in last_group and pred in last_group:
        return True
    return False


def compute_attitude_accuracy(
    results: Iterable[dict],
    question_num_options: Dict[str, int],
    grouped_min_options: int = 5,
    edge_group_size: int = 2,
) -> Tuple[float, int, int]:
    correct = 0
    total = 0

    for item in results:
        qid = item["question_id"]
        label = int(item["label"])
        pred = int(item["pred"])
        if qid not in question_num_options:
            raise KeyError(f"question_id {qid!r} not found in question file")

        num_options = question_num_options[qid]
        if is_attitude_match(
            label=label,
            pred=pred,
            num_options=num_options,
            grouped_min_options=grouped_min_options,
            edge_group_size=edge_group_size,
        ):
            correct += 1
        total += 1

    accuracy = correct / total if total else 0.0
    return accuracy, correct, total


def resolve_input_paths(paths: List[str]) -> List[Path]:
    if paths:
        return [Path(path).resolve() for path in paths]
    return sorted(
        path for path in SCRIPT_DIR.glob(DEFAULT_GLOB)
        if path.name != DEFAULT_OUTPUT.name
    )


def process_file(
    path: Path,
    grouped_min_options: int,
    edge_group_size: int,
    write_back: bool,
) -> dict:
    data = load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a top-level JSON object")

    config = data.get("config", {})
    results = data.get("results", [])
    question_file = config.get("question_file")
    if not question_file:
        raise ValueError(f"{path} missing config.question_file")

    question_num_options = load_question_num_options(Path(question_file))
    attitude_acc, correct, total = compute_attitude_accuracy(
        results=results,
        question_num_options=question_num_options,
        grouped_min_options=grouped_min_options,
        edge_group_size=edge_group_size,
    )

    metrics = data.setdefault("metrics", {})
    metrics["attitude_accuracy"] = attitude_acc
    metrics["attitude_correct"] = correct
    metrics["attitude_total"] = total
    metrics["attitude_rule"] = {
        "grouped_min_options": grouped_min_options,
        "edge_group_size": edge_group_size,
        "first_group": list(range(edge_group_size)),
        "last_group": "last edge_group_size options",
    }

    if write_back:
        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    return {
        "path": path,
        "method": config.get("method", "unknown"),
        "model": config.get("model", "unknown"),
        "num_shots": config.get("num_shots"),
        "original_accuracy": metrics.get("accuracy"),
        "attitude_accuracy": attitude_acc,
        "correct": correct,
        "total": total,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute grouped attitude accuracy for fewshot baseline result JSON files."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Result JSON paths. If omitted, scan current fewshot output directory.",
    )
    parser.add_argument(
        "--grouped-min-options",
        type=int,
        default=5,
        help="Only questions with at least this many options use grouped edge matching.",
    )
    parser.add_argument(
        "--edge-group-size",
        type=int,
        default=2,
        help="How many options on each edge are grouped together.",
    )
    parser.add_argument(
        "--write-back",
        action="store_true",
        help="Write attitude_accuracy and related fields back into each JSON file.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output JSON path for aggregated attitude metrics.",
    )
    args = parser.parse_args()

    paths = resolve_input_paths(args.paths)
    if not paths:
        raise SystemExit("No JSON files found.")

    rows = []
    for path in paths:
        rows.append(
            process_file(
                path=path,
                grouped_min_options=args.grouped_min_options,
                edge_group_size=args.edge_group_size,
                write_back=args.write_back,
            )
        )

    rows.sort(key=lambda row: row["attitude_accuracy"], reverse=True)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "grouped_min_options": args.grouped_min_options,
        "edge_group_size": args.edge_group_size,
        "files": [
            {
                "method": row["method"],
                "model": row["model"],
                "num_shots": row["num_shots"],
                "attitude_accuracy": row["attitude_accuracy"],
                "correct": row["correct"],
                "total": row["total"],
                "original_accuracy": row["original_accuracy"],
                "file": str(row["path"]),
            }
            for row in rows
        ],
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved aggregated attitude metrics to {output_path}")


if __name__ == "__main__":
    main()
