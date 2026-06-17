#!/usr/bin/env python3
"""
Baseline: Persona LLM - 使用生命史作为用户画像
OURS 数据集版本
"""

import json
import re
import argparse
import time
import hashlib
from pathlib import Path
from typing import Optional
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import entropy
from scipy.spatial.distance import jensenshannon
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jinja2 import Template
from config import DATA_DIR

# ---------------------------------------------------------------------------
# Profile template (formerly profile_template.py)
# ---------------------------------------------------------------------------

_ours_prompt_template_str = """
# 角色扮演说明
你是一个 AI 助手，需要模拟中国社区中的一位具体问卷受访者。
你的目标是严格从下面定义的人物画像出发，回答一个新的调查问卷问题。
你必须代入他/她的人生经历、背景、信念以及可能存在的偏见。

# 受访者画像
基于生命史访谈，这就是你要扮演的人物：

{{ life_history }}

# 任务
你将看到一个关于社区治理的“新”问卷问题。请以以上人物的身份来回答。

# 约束
1. **格式**：只能输出合法 JSON，不要用 markdown 代码块包裹。
2. **一致性**：结合生命史信息和已有回答线索，推断此人最可能的看法。
3. **推理**：关注每个选项的具体含义，而不只是答案频率。

# 输出格式
{
    "answer": "你为该人物预测的答案，一个单独的数字",
}

你的 answer 必须是一个单独的数字（从 0 开始），不要包含其他文字。

# 新问题
{{ new_question }}
"""

_OURS_PROFILE_TEMPLATE = Template(_ours_prompt_template_str)


def format_question_text(question: dict) -> str:
    q_text = question["question_text"]
    options = question["question_options"]
    options_text = "\n".join(options)
    return f"问题：{q_text}\n\n选项：\n{options_text}"


def format_ours_prompt(life_history: str, question: dict) -> str:
    new_question = format_question_text(question)
    return _OURS_PROFILE_TEMPLATE.render(
        life_history=life_history,
        new_question=new_question,
    )

# ---------------------------------------------------------------------------
from llm_config import (
    get_client,
    get_extra_body,
    get_output_filename,
    DEFAULT_MODEL,
    AVAILABLE_MODELS,
    get_reasoning_effort,
)

SYSTEM_MESSAGE = "你是一个社区问卷分析专家，擅长根据居民背景预测问卷回答。请严格按要求输出 JSON。"


def stable_user_seed(base_seed: int, user_id) -> int:
    """Create a deterministic per-user seed that is stable across processes."""
    seed_key = f"{base_seed}:{user_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "big")


def generate_length_matched_random_text(
    source_text: str,
    char_pool: np.ndarray,
    seed: int,
) -> str:
    """Generate random text with exactly the same character length as source_text.

    Whitespace characters are kept in their original positions so paragraph shape
    and line breaks stay aligned with the real life history.
    """
    rng = np.random.default_rng(seed)
    chars = []
    for ch in source_text:
        if ch.isspace():
            chars.append(ch)
        else:
            chars.append(str(rng.choice(char_pool)))
    random_text = "".join(chars)
    if len(random_text) != len(source_text):
        raise ValueError(
            f"Random life history length mismatch: {len(random_text)} != {len(source_text)}"
        )
    return random_text


def build_random_life_histories(life_histories: dict, random_seed: int) -> dict:
    """Replace each life history with same-length random text in the life_history slot."""
    corpus_chars = [
        ch
        for text in life_histories.values()
        for ch in text
        if not ch.isspace()
    ]
    if not corpus_chars:
        raise ValueError("Cannot build random life histories from an empty character pool.")

    char_pool = np.array(corpus_chars)
    return {
        user_id: generate_length_matched_random_text(
            source_text=life_history,
            char_pool=char_pool,
            seed=stable_user_seed(random_seed, user_id),
        )
        for user_id, life_history in life_histories.items()
    }


def parse_json_object(text: str) -> Optional[dict]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs"
DEFAULT_QUESTION_FILE = DATA_DIR / "test_questions.json"


def sanitize_model_tag(model_name: str) -> str:
    return model_name.replace("/", "_").replace(".", "_")


def load_data(data_dir: Path, question_file: Path):
    """加载问题、答案、生命史，并构建候选问题上的评测样本。

    question_file 支持两种格式：
      1. 问题定义文件（含 question_text/question_options）：使用 answers.json 全量答案过滤
      2. 答案文件（含 user_id + answer）：直接作为 eval_data
    """
    with open(data_dir / "questions.json", encoding="utf-8") as f:
        questions = {q["question_id"]: q for q in json.load(f)}

    with open(question_file, encoding="utf-8") as f:
        candidate_data = json.load(f)

    with open(data_dir / "personas.json", encoding="utf-8") as f:
        life_histories_list = json.load(f)
        life_histories = {item["user_id"]: item["life_history"] for item in life_histories_list}

    # 判断是否为平衡答案文件（第一条记录含 "user_id" 和 "answer"）
    is_balanced = (
        len(candidate_data) > 0
        and "user_id" in candidate_data[0]
        and "answer" in candidate_data[0]
    )

    if is_balanced:
        # 直接使用平衡答案文件中的 (user_id, question_id, answer) 条目
        eval_data = [
            item for item in candidate_data
            if item["user_id"] in life_histories
            and life_histories[item["user_id"]]
        ]
    else:
        # 旧逻辑：按 question_id 过滤全量答案
        candidate_qids = {q["question_id"] for q in candidate_data}
        with open(data_dir / "answers.json", encoding="utf-8") as f:
            raw_answers = json.load(f)
        eval_data = [
            item for item in raw_answers
            if item["question_id"] in candidate_qids
            and item["user_id"] in life_histories
            and life_histories[item["user_id"]]
        ]

    return questions, eval_data, life_histories


def call_llm(
    client,
    model: str,
    prompt: str,
    max_tokens: int = 4096,
    max_retries: int = 2,
) -> str:
    """调用 LLM API，失败或返回空时自动重试"""
    use_json_format = True
    extra_body = get_extra_body(model)
    reasoning_effort = get_reasoning_effort(model)

    for attempt in range(max_retries + 1):
        try:
            kwargs = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": 0,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            if use_json_format:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            result = response.choices[0].message.content.strip()
            if result:
                return result
            if attempt < max_retries:
                time.sleep(1)
        except Exception as e:
            err_str = str(e)
            if use_json_format and ("response_format" in err_str or "json_object" in err_str.lower()):
                print(f"[baseline] response_format not supported (attempt {attempt + 1}), falling back to plain call...")
                use_json_format = False
            else:
                print(f"[baseline] API error (attempt {attempt + 1}): {e}")
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    print(f"All {max_retries + 1} attempts exhausted, returning empty string.")
    return ""


def compute_distribution_metrics(preds: np.ndarray, labels: np.ndarray, num_classes: int) -> dict:
    """计算分布指标"""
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
    """按题目分别计算分布指标，EMD 归一化到 [0,1] 后按样本量加权平均"""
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
    random_seed: int = 42,
):
    data_dir_path = Path(data_dir)
    question_file_path = Path(question_file)

    print("Loading data...")
    questions, eval_data, life_histories = load_data(data_dir_path, question_file_path)

    print(f"Loaded life histories for {len(life_histories)} users")
    random_life_histories = build_random_life_histories(life_histories, random_seed)
    print(f"Generated length-matched random life histories with seed {random_seed}")

    filtered_test = eval_data
    print(f"Evaluation samples on candidate questions: {len(filtered_test)}")

    if max_samples:
        filtered_test = filtered_test[:max_samples]

    print(f"Test samples: {len(filtered_test)}")
    print(f"Using model: {model_name}")
    print(f"Using {num_workers} workers")

    client = get_client(model_name)

    # 线程安全计数器
    lock = threading.Lock()
    correct_count = 0
    total_count = 0
    results = []

    def process_item(item):
        user_id = item["user_id"]
        qid = item["question_id"]
        label = item["answer"]

        life_history = random_life_histories[user_id]
        question = questions[qid]
        num_options = len(question["question_options"])

        prompt = format_ours_prompt(life_history, question)
        response = call_llm(client, model_name, prompt)

        # 解析答案
        pred = -1
        parsed = parse_json_object(response)
        if parsed is not None:
            try:
                pred_num = int(parsed.get("answer", -1))
                if 0 <= pred_num < num_options:
                    pred = pred_num
            except (TypeError, ValueError):
                pass

        if pred < 0:
            match = re.search(r'\d+', response.strip())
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
            print(f"[{total_count}/{len(filtered_test)}] User: {result['user_id']}, Q: {result['question_id']}, GT: {result['label']}, Pred: {result['pred']}, {'✓' if result['pred'] == result['label'] else '✗'} | Running Acc: {running_acc:.4f}")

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

    if output_file:
        output_path = Path(output_file)
        final_output = output_path.parent / f"{output_path.stem}_{sanitize_model_tag(model_name)}{output_path.suffix}"
        final_output.parent.mkdir(parents=True, exist_ok=True)
        with open(final_output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "config": {
                        "method": "persona_random_lifehistory",
                        "model": model_name,
                        "data_dir": str(data_dir_path),
                        "question_file": str(question_file_path),
                        "random_seed": random_seed,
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
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_DIR / "baseline_persona_results.json"))
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"LLM model to use. Available: {', '.join(AVAILABLE_MODELS)}")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of parallel worker threads")
    parser.add_argument("--random_seed", type=int, default=42,
                        help="Seed for deterministic length-matched random life histories")
    args = parser.parse_args()

    run_baseline(
        data_dir=args.data_dir,
        question_file=args.question_file,
        output_file=args.output,
        max_samples=args.max_samples,
        model_name=args.model,
        num_workers=args.num_workers,
        random_seed=args.random_seed,
    )
