#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


DEFAULT_INPUT = Path("data/questions.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Randomly sample questions from questions.json."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the source question JSON file.",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=10,
        help="Number of questions to sample.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path for sampled questions. If omitted, print sampled questions to stdout.",
    )
    parser.add_argument(
        "--remaining-output",
        type=Path,
        default=None,
        help="Optional output path for the remaining unsampled questions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(questions, list):
        raise ValueError(f"Expected a list of questions in {args.input}")
    if args.num <= 0:
        raise ValueError(f"--num must be positive, got {args.num}")
    if args.num > len(questions):
        raise ValueError(
            f"Requested {args.num} questions, but only found {len(questions)} in {args.input}"
        )

    rng = random.Random(args.seed)
    sampled_indices = set(rng.sample(range(len(questions)), args.num))
    sampled = [question for idx, question in enumerate(questions) if idx in sampled_indices]
    remaining = [question for idx, question in enumerate(questions) if idx not in sampled_indices]

    sampled_text = json.dumps(sampled, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(sampled_text + "\n", encoding="utf-8")
        print(args.output)
    else:
        print(sampled_text)

    if args.remaining_output is not None:
        remaining_text = json.dumps(remaining, ensure_ascii=False, indent=2)
        args.remaining_output.parent.mkdir(parents=True, exist_ok=True)
        args.remaining_output.write_text(remaining_text + "\n", encoding="utf-8")
        print(args.remaining_output)


if __name__ == "__main__":
    main()
