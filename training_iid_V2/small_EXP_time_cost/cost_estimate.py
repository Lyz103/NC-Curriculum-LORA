#!/usr/bin/env python3
"""
Estimate API costs for four prompting strategies without making API calls.

Methods:
  - zeroshot
  - persona
  - fewshot_nopersona
  - persona_fewshot

Token heuristic:
  - Chinese CJK character: 0.6 token
  - ASCII character: 0.3 token
  - Other non-space character: 0.6 token
  - Output: fixed --output_tokens_per_call tokens per prompt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from config import DATA_DIR
from model_name_map import API_NAME_TO_PAPER, MODEL_PRICING, get_paper_name
from profile_template import format_ours_prompt, format_question_text


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_SHOT_QUESTION_FILE = DATA_DIR / "train_questions.json"
DEFAULT_QUESTION_FILE = DATA_DIR / "test_questions.json"

METHOD_ORDER = ["zeroshot", "persona", "fewshot_nopersona", "persona_fewshot"]
METHOD_LABELS = {
    "zeroshot": "ZeroShot",
    "persona": "Persona",
    "fewshot_nopersona": "FewShot (w/o P)",
    "persona_fewshot": "FewShot (w P)",
}


def load_data(data_dir: Path, shot_question_file: Path, question_file: Path):
    with open(data_dir / "questions.json", encoding="utf-8") as f:
        questions = {q["question_id"]: q for q in json.load(f)}

    with open(shot_question_file, encoding="utf-8") as f:
        shot_questions = json.load(f)
    shot_qids = {q["question_id"] for q in shot_questions}

    with open(question_file, encoding="utf-8") as f:
        candidate_data = json.load(f)

    with open(data_dir / "answers.json", encoding="utf-8") as f:
        all_answers = json.load(f)

    with open(data_dir / "personas.json", encoding="utf-8") as f:
        life_histories_list = json.load(f)
    life_histories = {
        item["user_id"]: item["life_history"]
        for item in life_histories_list
        if item.get("life_history")
    }

    is_answer_file = (
        len(candidate_data) > 0
        and "user_id" in candidate_data[0]
        and "answer" in candidate_data[0]
    )
    if is_answer_file:
        eval_data = [
            item for item in candidate_data
            if item["user_id"] in life_histories
        ]
    else:
        candidate_qids = {q["question_id"] for q in candidate_data}
        eval_data = [
            item for item in all_answers
            if item["question_id"] in candidate_qids
            and item["user_id"] in life_histories
        ]

    shot_answers = [
        item for item in all_answers
        if item["question_id"] in shot_qids
        and item["user_id"] in life_histories
    ]

    return questions, shot_answers, eval_data, life_histories


def build_user_history(shot_answers: list[dict], questions: dict[str, dict]) -> dict[int, list[dict]]:
    user_history = defaultdict(list)
    for item in shot_answers:
        qid = item["question_id"]
        if qid not in questions:
            continue
        user_history[item["user_id"]].append({
            "question_id": qid,
            "question_text": questions[qid]["question_text"],
            "options": questions[qid]["question_options"],
            "answer": item["answer"],
        })
    return dict(user_history)


def select_balanced_examples(other_answers: list[dict], num_shots: int) -> list[dict]:
    groups = defaultdict(list)
    for example in other_answers:
        groups[example["answer"]].append(example)

    selected = []
    for key in sorted(groups):
        groups[key].sort(key=lambda x: (x["question_id"], x["question_text"]))

    while len(selected) < num_shots:
        added_any = False
        for key in sorted(groups):
            if groups[key] and len(selected) < num_shots:
                selected.append(groups[key].pop(0))
                added_any = True
        if not added_any:
            break
    return selected


def estimate_text_tokens(text: str) -> float:
    total = 0.0
    for char in text:
        if "\u4e00" <= char <= "\u9fff":
            total += 0.6
        elif ord(char) < 128:
            total += 0.3
        elif not char.isspace():
            total += 0.6
    return total


def build_zeroshot_prompt(question: dict) -> str:
    question_text = format_question_text(question)
    return f"""You are answering a survey question about community governance in China. Please select the most appropriate option.

# Constraints
1. **Format**: Output valid JSON only. Do not wrap the output in markdown code blocks.

# Output Format
{{
    "answer": "Your direct answer to the question, a single number"
}}

Your answer should be a single number (starting from 0), without any other text.

# Question
{question_text}
"""


def build_fewshot_nopersona_prompt(question: dict, user_history: list[dict], num_shots: int) -> str:
    question_text = format_question_text(question)
    current_qid = question["question_id"]
    other_answers = [item for item in user_history if item["question_id"] != current_qid]
    selected_examples = select_balanced_examples(other_answers, num_shots)

    examples_text = []
    for i, example in enumerate(selected_examples, start=1):
        options_str = " | ".join(example["options"])
        examples_text.append(
            f"Example {i}:\n"
            f"  Q: {example['question_text']}\n"
            f"  Options: {options_str}\n"
            f"  This person's answer: {example['answer']}\n"
        )

    examples_section = (
        "No prior answered examples are available for this person.\n"
        if not examples_text else "\n".join(examples_text)
    )

    return f"""You are predicting how a specific person would answer a survey question about community governance in China.

Here are this person's answers to other survey questions:

{examples_section}
Based on this person's response patterns, predict how they would answer the following question.

# Constraints
1. **Format**: Output valid JSON only. Do not wrap the output in markdown code blocks.
2. **Consistency**: Use the prior answers to infer the person's likely view.
3. **Reasoning**: Focus on the meaning of each option, not just answer frequency.

# Output Format
{{
    "answer": "Your predicted answer for this person, a single number"
}}

Your answer should be a single number (starting from 0), without any other text.

# Question to predict
{question_text}
"""


def build_persona_fewshot_prompt(
    question: dict,
    user_history: list[dict],
    num_shots: int,
    life_history: str,
) -> str:
    question_text = format_question_text(question)
    current_qid = question["question_id"]
    other_answers = [item for item in user_history if item["question_id"] != current_qid]
    selected_examples = select_balanced_examples(other_answers, num_shots)

    examples_text = []
    for i, example in enumerate(selected_examples, start=1):
        options_str = " | ".join(example["options"])
        examples_text.append(
            f"Example {i}:\n"
            f"  Q: {example['question_text']}\n"
            f"  Options: {options_str}\n"
            f"  This person's answer: {example['answer']}\n"
        )

    examples_section = (
        "No prior answered examples are available for this person.\n"
        if not examples_text else "\n".join(examples_text)
    )

    return f"""You are predicting how a specific person would answer a survey question about community governance in China.

Here is background information about this person:
{life_history}

Here are this person's answers to other survey questions:

{examples_section}
Based on this person's background and response patterns, predict how they would answer the following question.

# Constraints
1. **Format**: Output valid JSON only. Do not wrap the output in markdown code blocks.
2. **Consistency**: Use both the life history and the prior answers to infer the person's likely view.
3. **Reasoning**: Focus on the meaning of each option, not just answer frequency.

# Output Format
{{
    "answer": "Your predicted answer for this person, a single number"
}}

Your answer should be a single number (starting from 0), without any other text.

# Question to predict
{question_text}
"""


def build_prompt(
    method: str,
    item: dict,
    questions: dict[str, dict],
    life_histories: dict[int, str],
    user_history: dict[int, list[dict]],
    num_shots: int,
) -> str:
    user_id = item["user_id"]
    question = questions[item["question_id"]]

    if method == "zeroshot":
        return build_zeroshot_prompt(question)
    if method == "persona":
        return format_ours_prompt(life_histories[user_id], question)
    if method == "fewshot_nopersona":
        return build_fewshot_nopersona_prompt(question, user_history.get(user_id, []), num_shots)
    if method == "persona_fewshot":
        return build_persona_fewshot_prompt(
            question,
            user_history.get(user_id, []),
            num_shots,
            life_histories[user_id],
        )
    raise ValueError(f"Unknown method: {method}")


def estimate_method_tokens(
    method: str,
    eval_data: list[dict],
    questions: dict[str, dict],
    life_histories: dict[int, str],
    user_history: dict[int, list[dict]],
    num_shots: int,
    output_tokens_per_call: int,
) -> dict:
    total_chars = 0
    total_input_tokens = 0.0
    for item in tqdm(eval_data, desc=f"Building {METHOD_LABELS[method]} prompts"):
        prompt = build_prompt(method, item, questions, life_histories, user_history, num_shots)
        total_chars += len(prompt)
        total_input_tokens += estimate_text_tokens(prompt)

    total_output_tokens = output_tokens_per_call * len(eval_data)
    return {
        "samples": len(eval_data),
        "avg_prompt_chars": total_chars / len(eval_data),
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "avg_input_tokens": total_input_tokens / len(eval_data),
    }


def estimate_cost_for_model(model_name: str, method_tokens: dict[str, dict]) -> dict[str, float | None]:
    price = MODEL_PRICING.get(model_name)
    if price is None:
        return {method: None for method in METHOD_ORDER}

    input_price_per_1k, output_price_per_1k = price
    costs = {}
    for method in METHOD_ORDER:
        tokens = method_tokens[method]
        input_cost = tokens["input_tokens"] / 1000 * input_price_per_1k
        output_cost = tokens["output_tokens"] / 1000 * output_price_per_1k
        costs[method] = input_cost + output_cost
    return costs


def format_cost(value: float | None) -> str:
    return "--" if value is None else f"{value:.4f}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate four prompting-method API costs without API calls."
    )
    parser.add_argument("--data_dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--shot_question_file", type=str, default=str(DEFAULT_SHOT_QUESTION_FILE))
    parser.add_argument("--question_file", type=str, default=str(DEFAULT_QUESTION_FILE))
    parser.add_argument("--num_shots", type=int, default=10)
    parser.add_argument("--output_tokens_per_call", type=int, default=5)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(MODEL_PRICING.keys()),
        help="Model API names to estimate. Defaults to all priced models.",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional path to write structured cost estimates as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    shot_question_file = Path(args.shot_question_file)
    question_file = Path(args.question_file)

    questions, shot_answers, eval_data, life_histories = load_data(
        data_dir, shot_question_file, question_file
    )
    user_history = build_user_history(shot_answers, questions)

    if args.max_samples:
        eval_data = eval_data[:args.max_samples]

    print("Cost estimation settings:")
    print(f"  Data dir               : {data_dir}")
    print(f"  Shot questions file    : {shot_question_file}")
    print(f"  Question file          : {question_file}")
    print(f"  Samples                : {len(eval_data)}")
    print(f"  Num shots              : {args.num_shots}")
    print(f"  Output tokens per call : {args.output_tokens_per_call}")
    print("  Token rule             : Chinese*0.6 + ASCII*0.3; other non-space*0.6")

    method_tokens = {}
    for method in METHOD_ORDER:
        method_tokens[method] = estimate_method_tokens(
            method=method,
            eval_data=eval_data,
            questions=questions,
            life_histories=life_histories,
            user_history=user_history,
            num_shots=args.num_shots,
            output_tokens_per_call=args.output_tokens_per_call,
        )

    print("\nToken totals:")
    print("Method              Samples  AvgChars  AvgInTok  InTokens    OutTokens")
    for method in METHOD_ORDER:
        tokens = method_tokens[method]
        print(
            f"{METHOD_LABELS[method]:<18}"
            f"{tokens['samples']:>7}  "
            f"{tokens['avg_prompt_chars']:>8.0f}  "
            f"{tokens['avg_input_tokens']:>8.1f}  "
            f"{tokens['input_tokens']:>9.0f}  "
            f"{tokens['output_tokens']:>9.0f}"
        )

    estimates = {}
    print("\nCost totals (USD):")
    print("Model                         ZeroShot   Persona   FewShot(w/o P)   FewShot(w P)")
    for model_name in args.models:
        costs = estimate_cost_for_model(model_name, method_tokens)
        estimates[model_name] = {
            "paper_name": get_paper_name(model_name),
            "costs": costs,
        }
        print(
            f"{get_paper_name(model_name):<28}"
            f"{format_cost(costs['zeroshot']):>9}  "
            f"{format_cost(costs['persona']):>8}  "
            f"{format_cost(costs['fewshot_nopersona']):>14}  "
            f"{format_cost(costs['persona_fewshot']):>13}"
        )

    if args.json:
        output = {
            "settings": {
                "data_dir": str(data_dir),
                "shot_question_file": str(shot_question_file),
                "question_file": str(question_file),
                "num_shots": args.num_shots,
                "output_tokens_per_call": args.output_tokens_per_call,
                "token_rule": "Chinese*0.6 + ASCII*0.3 + other_non_space*0.6",
            },
            "method_tokens": method_tokens,
            "models": estimates,
        }
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote JSON estimates to {out_path}")


if __name__ == "__main__":
    main()
