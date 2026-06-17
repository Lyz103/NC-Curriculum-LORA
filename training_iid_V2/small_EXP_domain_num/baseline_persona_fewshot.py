#!/usr/bin/env python3
"""
Baseline: Persona Few-shot LLM for domain_num experiment.

实验设置：
- 前 k 个 domain 作为 few-shot 来源
- 剩余 domain 作为测试题
- few-shot 示例必须与当前测试题拥有相同的选项数
"""

import argparse
import json
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from profile_template import format_question_text
from config import DATA_DIR
from llm_config import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    get_client,
    get_extra_body,
    get_reasoning_effort,
)

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs"
DEFAULT_DATA_DIR = THIS_DIR / "data"
DEFAULT_QUESTION_FILE = DEFAULT_DATA_DIR / "questions.json"
ORDERED_DOMAINS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9"]
DEFAULT_NUM_TRAIN_DOMAINS = 1


def sanitize_model_tag(model_name: str) -> str:
    return model_name.replace("/", "_").replace(".", "_")


def split_questions_by_domain(all_questions: list, num_train_domains: int) -> tuple[list, list]:
    if not (1 <= num_train_domains < len(ORDERED_DOMAINS)):
        raise ValueError(
            f"num_train_domains must be between 1 and {len(ORDERED_DOMAINS) - 1}, got {num_train_domains}"
        )
    train_domains = set(ORDERED_DOMAINS[:num_train_domains])
    test_domains = set(ORDERED_DOMAINS[num_train_domains:])
    shot_questions = [q for q in all_questions if q["question_id"].split("_")[0] in train_domains]
    test_questions = [q for q in all_questions if q["question_id"].split("_")[0] in test_domains]
    return shot_questions, test_questions


def load_data(data_dir: Path, question_file: Path, num_train_domains: int):
    """加载问题、答案、生命史，并按 domain 划分示例池与评测样本。"""
    with open(question_file, encoding="utf-8") as f:
        all_questions = json.load(f)
    questions = {q["question_id"]: q for q in all_questions}
    shot_questions, test_questions = split_questions_by_domain(all_questions, num_train_domains)
    shot_qids = {q["question_id"] for q in shot_questions}
    test_qids = {q["question_id"] for q in test_questions}

    with open(data_dir / "answers.json", encoding="utf-8") as f:
        all_answers = json.load(f)

    with open(data_dir / "personas.json", encoding="utf-8") as f:
        life_histories_list = json.load(f)
        life_histories = {item["user_id"]: item["life_history"] for item in life_histories_list}

    eval_data = [
        item for item in all_answers
        if item["question_id"] in test_qids
        and item["user_id"] in life_histories
        and life_histories[item["user_id"]]
    ]

    shot_answers = [
        item for item in all_answers
        if item["question_id"] in shot_qids
        and item["user_id"] in life_histories
        and life_histories[item["user_id"]]
    ]

    return questions, shot_questions, test_questions, shot_answers, eval_data, life_histories


def build_user_history(shot_answers: list, questions: dict) -> dict:
    """为每个用户构建历史回答记录。"""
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


def select_balanced_examples(
    other_answers: list,
    num_shots: Optional[int],
    target_num_options: int,
) -> list:
    """按答案值分组做 round-robin 采样，且 few-shot 示例与目标题选项数一致。

    当 num_shots 为 None 时，使用所有符合条件的示例。
    """
    compatible_answers = [
        example for example in other_answers
        if len(example["options"]) == target_num_options
    ]
    if num_shots is None:
        num_shots = len(compatible_answers)

    groups = defaultdict(list)
    for example in compatible_answers:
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


def build_fewshot_prompt(
    question: dict,
    user_history: list,
    num_shots: Optional[int],
    life_history: str,
) -> str:
    """构建 few-shot prompt。"""
    question_text = format_question_text(question)
    current_qid = question["question_id"]
    target_num_options = len(question["question_options"])

    other_answers = [item for item in user_history if item["question_id"] != current_qid]
    selected_examples = select_balanced_examples(other_answers, num_shots, target_num_options)

    examples_text = []
    for i, example in enumerate(selected_examples, start=1):
        options_str = " | ".join(example["options"])
        examples_text.append(
            f"Example {i}:\n"
            f"  Q: {example['question_text']}\n"
            f"  Options: {options_str}\n"
            f"  This person's answer: {example['answer']}\n"
        )

    if not examples_text:
        examples_section = (
            "No prior answered examples with the same number of options are available for this person.\n"
        )
    else:
        examples_section = "\n".join(examples_text)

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


def call_llm(
    client,
    prompt: str,
    model: str,
    max_tokens: int = 4096,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> str:
    """调用 LLM API，失败或返回空时自动重试。"""
    use_json_format = True

    for attempt in range(1, max_retries + 1):
        try:
            if use_json_format:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.6,
                    response_format={"type": "json_object"},
                    extra_body=get_extra_body(model),
                    reasoning_effort=get_reasoning_effort(model),
                )
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.6,
                    extra_body=get_extra_body(model),
                    reasoning_effort=get_reasoning_effort(model),
                )
            result = response.choices[0].message.content.strip()
            if result:
                return result
            print(f"[Retry {attempt}/{max_retries}] Empty response, retrying in {retry_delay}s...")
        except Exception as e:
            err_str = str(e)
            if use_json_format and ("response_format" in err_str or "json_object" in err_str.lower()):
                print(f"[Retry {attempt}/{max_retries}] response_format not supported, falling back to plain call...")
                use_json_format = False
            else:
                print(f"[Retry {attempt}/{max_retries}] API call failed: {e}")

        if attempt < max_retries:
            time.sleep(retry_delay)

    print(f"All {max_retries} retries exhausted, returning empty string.")
    return ""


def compute_distribution_metrics(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> dict:
    """计算分布指标。"""
    pred_counts = np.bincount(preds, minlength=num_classes).astype(float)
    label_counts = np.bincount(labels, minlength=num_classes).astype(float)

    pred_dist = pred_counts / pred_counts.sum()
    label_dist = label_counts / label_counts.sum()

    eps = 1e-10
    pred_dist_smooth = pred_dist + eps
    label_dist_smooth = label_dist + eps
    pred_dist_smooth /= pred_dist_smooth.sum()
    label_dist_smooth /= label_dist_smooth.sum()

    kl_div = entropy(label_dist_smooth, pred_dist_smooth)
    js_div = jensenshannon(label_dist_smooth, pred_dist_smooth) ** 2
    tvd = 0.5 * np.sum(np.abs(pred_dist - label_dist))

    pred_cdf = np.cumsum(pred_dist)
    label_cdf = np.cumsum(label_dist)
    emd = np.sum(np.abs(pred_cdf - label_cdf))

    return {
        "kl_divergence": kl_div,
        "js_divergence": js_div,
        "tvd": tvd,
        "emd": emd,
    }


def compute_per_question_metrics(results: list, questions: dict) -> dict:
    """按题目分别计算分布指标，EMD 归一化到 [0,1] 后按样本量加权平均。"""
    q_groups = {}
    for result in results:
        qid = result["question_id"]
        if qid not in q_groups:
            q_groups[qid] = {"preds": [], "labels": []}
        q_groups[qid]["preds"].append(result["pred"])
        q_groups[qid]["labels"].append(result["label"])

    weighted_metrics = {"kl_divergence": 0.0, "js_divergence": 0.0, "tvd": 0.0, "emd": 0.0}
    total_samples = 0

    for qid, group in q_groups.items():
        n = len(group["preds"])
        num_classes = len(questions[qid]["question_options"])
        metrics = compute_distribution_metrics(
            np.array(group["preds"]),
            np.array(group["labels"]),
            num_classes,
        )
        if num_classes > 1:
            metrics["emd"] = metrics["emd"] / (num_classes - 1)
        for key in weighted_metrics:
            weighted_metrics[key] += n * metrics[key]
        total_samples += n

    return {key: value / total_samples for key, value in weighted_metrics.items()}


def run_baseline(
    data_dir: str,
    question_file: str,
    output_file: str = None,
    max_samples: int = None,
    num_shots: Optional[int] = None,
    model_name: str = DEFAULT_MODEL,
    num_workers: int = 8,
    num_train_domains: int = DEFAULT_NUM_TRAIN_DOMAINS,
):
    """运行 few-shot baseline。"""
    data_dir_path = Path(data_dir)
    question_file_path = Path(question_file)

    print("Loading data...")
    questions, shot_questions, test_questions, shot_answers, eval_data, life_histories = load_data(
        data_dir_path,
        question_file_path,
        num_train_domains,
    )

    print("Building user history...")
    user_history = build_user_history(shot_answers, questions)
    print(f"Built history for {len(user_history)} users")
    print(f"Loaded life histories for {len(life_histories)} users")
    print(f"Question file: {question_file_path}")
    print(f"num_train_domains: {num_train_domains}")
    print(f"train_domains: {ORDERED_DOMAINS[:num_train_domains]}")
    print(f"test_domains: {ORDERED_DOMAINS[num_train_domains:]}")
    print(f"Few-shot questions: {len(shot_questions)}")
    print(f"Test questions: {len(test_questions)}")
    print(f"Evaluation samples on candidate questions: {len(eval_data)}")

    filtered_test = eval_data
    if max_samples:
        filtered_test = filtered_test[:max_samples]

    print(f"Test samples: {len(filtered_test)}")
    print(f"Using model: {model_name}")
    print(f"Reasoning effort: {get_reasoning_effort(model_name) or 'default'}")
    print(f"Using {num_workers} workers")
    if num_shots is None:
        print("Using all compatible shots from the selected train domains")
    else:
        print(f"Using {num_shots} shots")

    client = get_client(model_name)

    lock = threading.Lock()
    correct_count = 0
    total_count = 0
    results = []

    def process_item(item: dict):
        user_id = item["user_id"]
        qid = item["question_id"]
        label = item["answer"]

        question = questions[qid]
        num_options = len(question["question_options"])
        history = user_history.get(user_id, [])
        life_history = life_histories[user_id]

        prompt = build_fewshot_prompt(question, history, num_shots, life_history)
        response = call_llm(client, prompt, model_name, max_tokens=4096)

        pred = -1
        try:
            json_match = re.search(r"\{[^}]+\}", response)
            if json_match:
                parsed = json.loads(json_match.group())
                pred_num = int(parsed.get("answer", -1))
                if 0 <= pred_num < num_options:
                    pred = pred_num
        except (json.JSONDecodeError, ValueError):
            pass

        if pred < 0:
            match = re.search(r"\d+", response.strip())
            if match:
                pred_num = int(match.group())
                if 0 <= pred_num < num_options:
                    pred = pred_num

        if pred < 0:
            pred = np.random.randint(0, num_options)

        return {
            "user_id": user_id,
            "question_id": qid,
            "label": label,
            "pred": pred,
            "response": response.strip(),
        }

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_item, item): item for item in filtered_test}
        for future in tqdm(as_completed(futures), total=len(filtered_test), desc="Predicting"):
            result = future.result()
            with lock:
                results.append(result)
                total_count += 1
                if result["pred"] == result["label"]:
                    correct_count += 1
                running_acc = correct_count / total_count
            print(
                f"[{total_count}/{len(filtered_test)}] "
                f"User: {result['user_id']}, Q: {result['question_id']}, "
                f"GT: {result['label']}, Pred: {result['pred']}, "
                f"{'✓' if result['pred'] == result['label'] else '✗'} | Running Acc: {running_acc:.4f}"
            )

    all_preds = np.array([result["pred"] for result in results])
    all_labels = np.array([result["label"] for result in results])

    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    dist_metrics = compute_per_question_metrics(results, questions)

    print("\n" + "=" * 50)
    print("Final Results (Individual Metrics):")
    print("=" * 50)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 (macro): {f1_macro:.4f}")
    print(f"F1 (weighted): {f1_weighted:.4f}")

    print("\n" + "=" * 50)
    print("Population Distribution Metrics:")
    print("=" * 50)
    print(f"KL Divergence: {dist_metrics['kl_divergence']:.4f}")
    print(f"JS Divergence: {dist_metrics['js_divergence']:.4f}")
    print(f"TVD: {dist_metrics['tvd']:.4f}")
    print(f"EMD: {dist_metrics['emd']:.4f}")

    if output_file:
        output_path = Path(output_file)
        base_name = output_path.stem
        if not base_name.endswith("_fewshot"):
            base_name = f"{base_name}_fewshot"
        modified_name = f"{base_name}{output_path.suffix}"

        final_output = output_path.parent / f"{Path(modified_name).stem}_{sanitize_model_tag(model_name)}{Path(modified_name).suffix}"
        final_output.parent.mkdir(parents=True, exist_ok=True)
        with open(final_output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": {
                        "method": "persona_fewshot",
                        "model": model_name,
                        "num_shots": num_shots if num_shots is not None else "auto_all_compatible",
                        "num_train_domains": num_train_domains,
                        "train_domains": ORDERED_DOMAINS[:num_train_domains],
                        "test_domains": ORDERED_DOMAINS[num_train_domains:],
                        "data_dir": str(data_dir_path),
                        "question_file": str(question_file_path),
                    },
                    "metrics": {
                        "accuracy": accuracy,
                        "f1_macro": f1_macro,
                        "f1_weighted": f1_weighted,
                        **dist_metrics,
                    },
                    "results": results,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"\nResults saved to {final_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--question_file", type=str, default=str(DEFAULT_QUESTION_FILE))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_DIR / "baseline_persona_results.json"))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_shots", type=int, default=None,
                        help="Maximum number of shots. Default: use all compatible training-domain questions")
    parser.add_argument("--num_train_domains", type=int, default=DEFAULT_NUM_TRAIN_DOMAINS,
                        help="Use the first k domains as few-shot pool, and evaluate on the remaining domains")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"LLM model to use. Available: {', '.join(AVAILABLE_MODELS)}")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of parallel worker threads")
    args = parser.parse_args()

    run_baseline(
        data_dir=args.data_dir,
        question_file=args.question_file,
        output_file=args.output,
        max_samples=args.max_samples,
        num_shots=args.num_shots,
        model_name=args.model,
        num_workers=args.num_workers,
        num_train_domains=args.num_train_domains,
    )
