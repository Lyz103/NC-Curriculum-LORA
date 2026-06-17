#!/usr/bin/env python3
"""
Baseline: Zero-shot LLM (no persona, no fewshot) - 直接问问题，不添加任何用户信息。
相同问题只调用一次 LLM（按 question_id 缓存），对所有用户复用同一预测。
OURS 数据集版本
"""

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines_iid.profile_template import format_question_text
from config import DATA_DIR
from llm_config import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    get_client,
    get_extra_body,
    get_output_filename,
    get_reasoning_effort,
)

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs" / "zeroshot"
DEFAULT_QUESTION_FILE = DATA_DIR / "test_questions.json"


def load_data(data_dir: Path, question_file: Path):
    """加载问题和答案，构建评测样本。"""
    with open(data_dir / "questions.json", encoding="utf-8") as f:
        questions = {q["question_id"]: q for q in json.load(f)}

    with open(question_file, encoding="utf-8") as f:
        candidate_data = json.load(f)

    with open(data_dir / "answers.json", encoding="utf-8") as f:
        all_answers = json.load(f)

    with open(data_dir / "personas.json", encoding="utf-8") as f:
        life_histories_list = json.load(f)
        # 仅用于保持与其他 baseline 相同的用户集合
        valid_user_ids = {
            item["user_id"]
            for item in life_histories_list
            if item["life_history"]
        }

    # 判断是否为平衡答案文件
    is_balanced = (
        len(candidate_data) > 0
        and "user_id" in candidate_data[0]
        and "answer" in candidate_data[0]
    )

    if is_balanced:
        eval_data = [item for item in candidate_data if item["user_id"] in valid_user_ids]
    else:
        candidate_qids = {q["question_id"] for q in candidate_data}
        eval_data = [
            item for item in all_answers
            if item["question_id"] in candidate_qids
            and item["user_id"] in valid_user_ids
        ]

    return questions, eval_data


def build_zeroshot_prompt(question: dict) -> str:
    """构建 zero-shot prompt（不含任何用户信息）。"""
    question_text = format_question_text(question)

    return f"""You are answering a survey question about community governance in China. Please select the most appropriate option.

# Constraints
1. **Format**: Output valid JSON only. Do not wrap the output in markdown code blocks.

# Output Format
{{
    "answer": "Your direct answer to the question, a single number",
    "reasoning": "Brief explanation for your choice (within 10 words)"
}}

Your answer should be a single number (starting from 0), without any other text.

# Question
{question_text}
"""


def call_llm(client, prompt: str, model: str, max_retries: int = 3, retry_delay: float = 2.0) -> str:
    """调用 LLM API，失败或返回空时自动重试。"""
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4096,
                temperature=0,
                extra_body=get_extra_body(model),
                reasoning_effort=get_reasoning_effort(model),
            )
            result = response.choices[0].message.content.strip()
            if result:
                print("OUTPUT:", result)
                return result
            print(f"[Retry {attempt}/{max_retries}] Empty response, retrying in {retry_delay}s...")
        except Exception as e:
            print(f"[Retry {attempt}/{max_retries}] API call failed: {e}")

        if attempt < max_retries:
            time.sleep(retry_delay)

    print(f"All {max_retries} retries exhausted, returning empty string.")
    return ""


def compute_distribution_metrics(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> dict:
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
    q_groups = {}
    for r in results:
        qid = r["question_id"]
        if qid not in q_groups:
            q_groups[qid] = {"preds": [], "labels": []}
        q_groups[qid]["preds"].append(r["pred"])
        q_groups[qid]["labels"].append(r["label"])

    weighted_metrics = {"kl_divergence": 0.0, "js_divergence": 0.0, "tvd": 0.0, "emd": 0.0}
    total_samples = 0

    for qid, group in q_groups.items():
        n = len(group["preds"])
        num_classes = len(questions[qid]["question_options"])
        m = compute_distribution_metrics(
            np.array(group["preds"]),
            np.array(group["labels"]),
            num_classes,
        )
        if num_classes > 1:
            m["emd"] = m["emd"] / (num_classes - 1)
        for k in weighted_metrics:
            weighted_metrics[k] += n * m[k]
        total_samples += n

    return {k: v / total_samples for k, v in weighted_metrics.items()}


def run_baseline(
    data_dir: str,
    question_file: str,
    output_file: str = None,
    max_samples: int = None,
    model_name: str = DEFAULT_MODEL,
    num_workers: int = 8,
):
    """运行 zero-shot baseline，相同题目只调用一次 LLM。"""
    print("Loading data...")
    questions, eval_data = load_data(Path(data_dir), Path(question_file))

    if max_samples:
        eval_data = eval_data[:max_samples]

    print(f"Test samples: {len(eval_data)}")
    print(f"Using model: {model_name}")
    print(f"Num workers: {num_workers}")

    client = get_client(model_name)

    # 缓存：同一问题只调用一次 LLM
    question_cache = {}
    cache_lock = threading.Lock()

    results = [None] * len(eval_data)

    correct_count = 0
    total_count = 0
    lock = threading.Lock()

    def process_item(idx, item):
        nonlocal correct_count, total_count
        user_id = item["user_id"]
        qid = item["question_id"]
        label = item["answer"]

        question = questions[qid]
        num_options = len(question["question_options"])

        # 检查缓存（thread-safe）
        with cache_lock:
            cached = question_cache.get(qid)

        if cached is not None:
            pred, response = cached
        else:
            prompt = build_zeroshot_prompt(question)
            response = call_llm(client, prompt, model_name)

            pred = -1
            try:
                json_match = re.search(r'\{[^}]+\}', response)
                if json_match:
                    parsed = json.loads(json_match.group())
                    pred_num = int(parsed.get("answer", -1))
                    if 0 <= pred_num < num_options:
                        pred = pred_num
            except (json.JSONDecodeError, ValueError):
                pass

            if pred < 0:
                match = re.search(r'\d+', response.strip())
                if match:
                    pred_num = int(match.group())
                    if 0 <= pred_num < num_options:
                        pred = pred_num

            if pred < 0:
                pred = np.random.randint(0, num_options)

            with cache_lock:
                question_cache[qid] = (pred, response)

        with lock:
            correct_count += 1 if pred == label else 0
            total_count += 1
            running_acc = correct_count / total_count
            print(
                f"[{total_count}/{len(eval_data)}] "
                f"User: {user_id}, Q: {qid}, GT: {label}, Pred: {pred}, "
                f"{'✓' if pred == label else '✗'} | Running Acc: {running_acc:.4f}"
            )

        results[idx] = {
            "user_id": user_id,
            "question_id": qid,
            "label": label,
            "pred": pred,
            "response": response.strip(),
        }

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(process_item, idx, item): idx for idx, item in enumerate(eval_data)}
        for future in tqdm(as_completed(futures), total=len(eval_data), desc="Predicting"):
            future.result()

    all_preds = np.array([r["pred"] for r in results])
    all_labels = np.array([r["label"] for r in results])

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

    print(f"\nUnique questions: {len(question_cache)}")

    if output_file:
        output_path = Path(output_file)
        final_output = output_path.parent / get_output_filename(output_path.name, model_name)
        final_output.parent.mkdir(parents=True, exist_ok=True)
        with open(final_output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": {
                        "method": "zeroshot",
                        "model": model_name,
                        "data_dir": str(data_dir),
                        "question_file": str(question_file),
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
    parser.add_argument("--data_dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--question_file", type=str, default=str(DEFAULT_QUESTION_FILE))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_DIR / "baseline_zeroshot_results.json"))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"LLM model to use. Available: {', '.join(AVAILABLE_MODELS)}")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of worker threads for parallel prediction")
    args = parser.parse_args()

    run_baseline(
        data_dir=args.data_dir,
        question_file=args.question_file,
        output_file=args.output,
        max_samples=args.max_samples,
        model_name=args.model,
        num_workers=args.workers,
    )
