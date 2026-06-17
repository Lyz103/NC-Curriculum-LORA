#!/usr/bin/env python3
"""
Baseline: persona + question-level answer distribution for person_num experiment.

实验设置：
- 前 k 个有效用户作为训练用户
- 剩余所有有效用户作为测试用户
- 对每一道题，统计前 k 个训练用户在该题上的答案分布
- 测试时将目标用户 persona + 当前题的训练用户答案分布一起放入 prompt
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
DEFAULT_TRAIN_USER_COUNT = 10


def sanitize_model_tag(model_name: str) -> str:
    return model_name.replace("/", "_").replace(".", "_")


def load_data(data_dir: Path, question_file: Path, train_user_count: int):
    """加载数据，并按 persona 文件中的前 k 个有效用户做 train/test 划分。"""
    with open(question_file, encoding="utf-8") as f:
        all_questions = json.load(f)
    questions = {q["question_id"]: q for q in all_questions}

    with open(data_dir / "answers.json", encoding="utf-8") as f:
        all_answer_records = json.load(f)

    with open(data_dir / "personas.json", encoding="utf-8") as f:
        persona_records = json.load(f)

    answers_by_user = defaultdict(dict)
    for item in all_answer_records:
        answers_by_user[item["user_id"]][item["question_id"]] = item["answer"]

    life_histories = {
        item["user_id"]: item["life_history"]
        for item in persona_records
    }

    ordered_valid_uids = [
        item["user_id"]
        for item in persona_records
        if item["user_id"] in answers_by_user and item["life_history"]
    ]
    if len(ordered_valid_uids) <= 1:
        raise ValueError(
            f"Not enough valid users for split: total_valid_users={len(ordered_valid_uids)}"
        )
    if train_user_count <= 0:
        raise ValueError(f"train_user_count must be positive, got {train_user_count}")
    if train_user_count >= len(ordered_valid_uids):
        raise ValueError(
            f"train_user_count={train_user_count} must be smaller than total_valid_users={len(ordered_valid_uids)} "
            "so that at least one test user remains"
        )

    train_uids = ordered_valid_uids[:train_user_count]
    test_uids = ordered_valid_uids[train_user_count:]
    train_uid_set = set(train_uids)
    test_uid_set = set(test_uids)

    train_answers = {
        uid: dict(answers_by_user[uid])
        for uid in train_uids
    }
    eval_data = [
        item for item in all_answer_records
        if item["user_id"] in test_uid_set
        and item["question_id"] in questions
        and item["user_id"] in life_histories
        and life_histories[item["user_id"]]
    ]

    train_answer_records = [
        item for item in all_answer_records
        if item["user_id"] in train_uid_set
        and item["question_id"] in questions
    ]

    return (
        questions,
        train_answers,
        train_answer_records,
        eval_data,
        life_histories,
        train_uids,
        test_uids,
    )


def build_question_distribution_map(
    questions: dict,
    train_answer_records: list,
) -> dict:
    """统计每道题在训练用户上的答案分布。"""
    distribution_map = {}
    grouped_records = defaultdict(list)

    for item in train_answer_records:
        grouped_records[item["question_id"]].append(item["answer"])

    for qid, question in questions.items():
        num_options = len(question["question_options"])
        counts = [0] * num_options
        for answer in grouped_records.get(qid, []):
            if 0 <= answer < num_options:
                counts[answer] += 1
        total = sum(counts)
        if total > 0:
            probs = [count / total for count in counts]
        else:
            probs = [0.0] * num_options

        distribution_map[qid] = {
            "counts": counts,
            "probs": probs,
            "total": total,
        }

    return distribution_map


def format_distribution_block(question: dict, distribution_info: dict) -> str:
    total = distribution_info["total"]
    if total <= 0:
        return (
            "No training-user answers are available for this question.\n"
        )

    lines = [
        f"Training-user answer distribution for this exact question (n={total}):"
    ]
    for idx, option_text in enumerate(question["question_options"]):
        count = distribution_info["counts"][idx]
        prob = distribution_info["probs"][idx]
        lines.append(
            f"- Option {idx}: {option_text} | count={count} | ratio={prob:.2%}"
        )
    return "\n".join(lines)


def build_distribution_prompt(
    question: dict,
    life_history: str,
    distribution_info: dict,
    train_user_count: int,
) -> str:
    question_text = format_question_text(question)
    distribution_block = format_distribution_block(question, distribution_info)

    return f"""You are predicting how a specific person would answer a survey question about community governance in China.

Here is background information about this person:
{life_history}

Here is the answer distribution of the first {train_user_count} training users on this exact question:
{distribution_block}

Use the distribution above as a population prior, but do not blindly follow the majority option. Combine the person's background with the question-level distribution to infer this specific person's answer.

# Constraints
1. Format: Output valid JSON only. Do not wrap the output in markdown code blocks.
2. Use both the life history and the training-user answer distribution.
3. The final answer must be a single option index number starting from 0.

# Output Format
{{
    "answer": "Your predicted answer for this person, a single number"
}}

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
                    temperature=0,
                    response_format={"type": "json_object"},
                    extra_body=get_extra_body(model),
                    reasoning_effort=get_reasoning_effort(model),
                )
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0,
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
    train_user_count: int = DEFAULT_TRAIN_USER_COUNT,
):
    """运行 persona + question distribution baseline。"""
    data_dir_path = Path(data_dir)
    question_file_path = Path(question_file)

    if num_shots is not None:
        print("[Warning] --num_shots is deprecated in person_num baseline and will be ignored.")

    print("Loading data...")
    (
        questions,
        train_answers,
        train_answer_records,
        eval_data,
        life_histories,
        train_uids,
        test_uids,
    ) = load_data(
        data_dir_path,
        question_file_path,
        train_user_count,
    )
    question_distribution_map = build_question_distribution_map(questions, train_answer_records)

    print(f"Loaded life histories for {len(life_histories)} users")
    print(f"Question file: {question_file_path}")
    print(f"Train users: {len(train_uids)}")
    print(f"Test users: {len(test_uids)}")
    print(f"train_user_ids: {train_uids}")
    print(f"test_user_ids: {test_uids}")
    print(f"Questions: {len(questions)}")
    print(f"Train answer entries: {sum(len(v) for v in train_answers.values())}")
    print(f"Evaluation samples: {len(eval_data)}")

    filtered_test = eval_data
    if max_samples:
        filtered_test = filtered_test[:max_samples]

    print(f"Test samples: {len(filtered_test)}")
    print(f"Using model: {model_name}")
    print(f"Using {num_workers} workers")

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
        life_history = life_histories[user_id]
        distribution_info = question_distribution_map[qid]

        prompt = build_distribution_prompt(
            question=question,
            life_history=life_history,
            distribution_info=distribution_info,
            train_user_count=len(train_uids),
        )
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
            "train_distribution_total": distribution_info["total"],
            "train_distribution_counts": distribution_info["counts"],
            "train_distribution_probs": distribution_info["probs"],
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
        if not base_name.endswith("_distribution"):
            base_name = f"{base_name}_distribution"
        modified_name = f"{base_name}{output_path.suffix}"

        final_output = output_path.parent / f"{Path(modified_name).stem}_{sanitize_model_tag(model_name)}{Path(modified_name).suffix}"
        final_output.parent.mkdir(parents=True, exist_ok=True)
        with open(final_output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": {
                        "method": "persona_question_distribution",
                        "model": model_name,
                        "train_user_count": len(train_uids),
                        "num_test_users": len(test_uids),
                        "train_user_ids": train_uids,
                        "test_user_ids": test_uids,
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
                        help="Deprecated and ignored in person_num baseline")
    parser.add_argument("--train-user-count", type=int, default=DEFAULT_TRAIN_USER_COUNT,
                        help="Use the first k valid users in persona file order for train distribution; remaining users are used for test")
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
        train_user_count=args.train_user_count,
    )
