#!/usr/bin/env python3
"""
Baseline: Split Persona LLM - 使用拆分后的生命史子集作为用户画像

默认行为：
- 使用 split_persona/data 下的数据
- 跑完 4 段生命史的所有非空组合
- 默认跳过 1234（完整四段），因为完整 persona baseline 已单独跑过
"""

import argparse
import itertools
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
from jinja2 import Template
from scipy.spatial.distance import jensenshannon
from scipy.stats import entropy
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR
from llm_config import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    get_client,
    get_extra_body,
    get_reasoning_effort,
)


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

SYSTEM_MESSAGE = "你是一个社区问卷分析专家，擅长根据居民背景预测问卷回答。请严格按要求输出 JSON。"

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_SPLIT_DATA_DIR = THIS_DIR / "split_persona" / "data"
DEFAULT_OUTPUT_DIR = THIS_DIR / "outputs" / "split_persona"
DEFAULT_QUESTION_FILE = DEFAULT_SPLIT_DATA_DIR / "test_questions.json"
DEFAULT_PARTS_FILE = DEFAULT_SPLIT_DATA_DIR / "persona_parts.json"

PERSONA_PART_ORDER = [
    "basic_information_and_growth",
    "education_work_and_migration",
    "marriage_family_and_care",
    "community_interaction_and_values",
]
PERSONA_PART_LABELS = {
    "basic_information_and_growth": "基本信息与成长背景",
    "education_work_and_migration": "教育、工作与迁移经历",
    "marriage_family_and_care": "婚姻家庭与照料责任",
    "community_interaction_and_values": "社区互动与价值取向",
}
PERSONA_PART_DIGITS = {str(index): key for index, key in enumerate(PERSONA_PART_ORDER, start=1)}
PERSONA_MODE_ALIASES = {
    "all": "1234",
    "full": "1234",
    "parts_all": "1234",
    "part1": "1",
    "part2": "2",
    "part3": "3",
    "part4": "4",
}
PERSONA_SUBSET_CODES = [
    "".join(combo)
    for r in range(1, len(PERSONA_PART_ORDER) + 1)
    for combo in itertools.combinations(PERSONA_PART_DIGITS.keys(), r)
]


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


def sanitize_model_tag(model_name: str) -> str:
    return model_name.replace("/", "_").replace(".", "_")


def canonicalize_subset_mode(raw_mode: str) -> str:
    if not raw_mode:
        raise ValueError("subset mode cannot be empty")

    normalized = raw_mode.strip().lower().replace("+", "").replace(",", "").replace("_", "")
    normalized = PERSONA_MODE_ALIASES.get(normalized, normalized)

    digits = []
    for char in normalized:
        if char not in PERSONA_PART_DIGITS:
            raise ValueError(
                f"Invalid subset mode `{raw_mode}`. "
                f"Supported values: {PERSONA_SUBSET_CODES} or aliases {sorted(PERSONA_MODE_ALIASES.keys())}"
            )
        if char not in digits:
            digits.append(char)

    digits.sort()
    canonical = "".join(digits)
    if canonical not in PERSONA_SUBSET_CODES:
        raise ValueError(
            f"Invalid subset mode `{raw_mode}` -> `{canonical}`. Supported: {PERSONA_SUBSET_CODES}"
        )
    return canonical


def get_subset_codes(include_full: bool = False) -> list[str]:
    if include_full:
        return PERSONA_SUBSET_CODES[:]
    return [code for code in PERSONA_SUBSET_CODES if code != "1234"]


def subset_code_to_part_keys(subset_code: str) -> list[str]:
    return [PERSONA_PART_DIGITS[digit] for digit in subset_code]


def subset_code_to_label(subset_code: str) -> str:
    labels = [PERSONA_PART_LABELS[key] for key in subset_code_to_part_keys(subset_code)]
    return " + ".join(labels)


def format_persona_from_parts(parts: dict, subset_code: str) -> str:
    sections = []
    for key in subset_code_to_part_keys(subset_code):
        content = str(parts.get(key, "") or "").strip()
        if not content:
            continue
        sections.append(f"{PERSONA_PART_LABELS[key]}：\n{content}")
    return "\n\n".join(sections).strip()


def load_split_personas(parts_file: Path, subset_code: str) -> dict[int, str]:
    with open(parts_file, encoding="utf-8") as f:
        raw = json.load(f)

    items = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    personas = {}
    for item in items:
        uid = item["user_id"]
        parts = item.get("life_history_parts", {})
        persona = format_persona_from_parts(parts, subset_code)
        if persona:
            personas[uid] = persona
    return personas


def load_data(data_dir: Path, question_file: Path, personas: dict[int, str]):
    with open(data_dir / "questions.json", encoding="utf-8") as f:
        questions = {q["question_id"]: q for q in json.load(f)}

    with open(question_file, encoding="utf-8") as f:
        candidate_data = json.load(f)

    is_balanced = (
        len(candidate_data) > 0
        and "user_id" in candidate_data[0]
        and "answer" in candidate_data[0]
    )

    if is_balanced:
        eval_data = [
            item for item in candidate_data
            if item["user_id"] in personas and personas[item["user_id"]].strip()
        ]
    else:
        candidate_qids = {q["question_id"] for q in candidate_data}
        with open(data_dir / "answers.json", encoding="utf-8") as f:
            raw_answers = json.load(f)
        eval_data = [
            item for item in raw_answers
            if item["question_id"] in candidate_qids
            and item["user_id"] in personas
            and personas[item["user_id"]].strip()
        ]

    return questions, eval_data


def call_llm(
    client,
    model: str,
    prompt: str,
    max_tokens: int = 4096,
    max_retries: int = 2,
) -> str:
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
                print(f"[baseline_split_persona] response_format not supported (attempt {attempt + 1}), falling back to plain call...")
                use_json_format = False
            else:
                print(f"[baseline_split_persona] API error (attempt {attempt + 1}): {e}")
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    print(f"All {max_retries + 1} attempts exhausted, returning empty string.")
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


def build_subset_output_path(output_file: Path, subset_code: str, model_name: str) -> Path:
    stem = f"{output_file.stem}_{subset_code}"
    filename = f"{stem}_{sanitize_model_tag(model_name)}{output_file.suffix}"
    return output_file.parent / filename


def run_single_subset(
    data_dir: str,
    question_file: str,
    parts_file: str,
    subset_code: str,
    output_file: str,
    max_samples: int,
    model_name: str,
    num_workers: int,
    skip_existing: bool,
    progress_interval: int,
):
    data_dir_path = Path(data_dir)
    question_file_path = Path(question_file)
    parts_file_path = Path(parts_file)
    output_path = Path(output_file)

    final_output = build_subset_output_path(output_path, subset_code, model_name)
    if skip_existing and final_output.exists():
        print(f"[skip] subset={subset_code} ({subset_code_to_label(subset_code)}) already exists: {final_output}")
        return {"subset_code": subset_code, "skipped": True, "output_file": str(final_output)}

    print("\n" + "=" * 80)
    print(f"Running subset {subset_code}: {subset_code_to_label(subset_code)}")
    print("=" * 80)

    personas = load_split_personas(parts_file_path, subset_code)
    print(f"Loaded split personas for {len(personas)} users from {parts_file_path}")

    questions, eval_data = load_data(data_dir_path, question_file_path, personas)
    print(f"Evaluation samples on candidate questions: {len(eval_data)}")

    filtered_test = eval_data[:max_samples] if max_samples else eval_data
    print(f"Test samples: {len(filtered_test)}")
    print(f"Using model: {model_name}")
    print(f"Using {num_workers} workers")

    client = get_client(model_name)

    lock = threading.Lock()
    correct_count = 0
    total_count = 0
    results = []

    def process_item(item):
        user_id = item["user_id"]
        qid = item["question_id"]
        label = item["answer"]

        life_history = personas[user_id]
        question = questions[qid]
        num_options = len(question["question_options"])

        prompt = format_ours_prompt(life_history, question)
        response = call_llm(client, model_name, prompt)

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
        for future in tqdm(as_completed(futures), total=len(filtered_test), desc=f"Predicting subset {subset_code}"):
            result = future.result()
            with lock:
                results.append(result)
                total_count += 1
                if result["pred"] == result["label"]:
                    correct_count += 1
                running_acc = correct_count / total_count
            if (
                progress_interval > 0
                and (total_count % progress_interval == 0 or total_count == len(filtered_test))
            ):
                print(
                    f"[{total_count}/{len(filtered_test)}] subset={subset_code} "
                    f"running_acc={running_acc:.4f}"
                )

    all_preds = np.array([r["pred"] for r in results])
    all_labels = np.array([r["label"] for r in results])

    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    dist_metrics = compute_per_question_metrics(results, questions)

    print("\n" + "=" * 50)
    print(f"Final Results for subset {subset_code}")
    print("=" * 50)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 (macro): {f1_macro:.4f}")
    print(f"F1 (weighted): {f1_weighted:.4f}")
    print(f"KL Divergence: {dist_metrics['kl_divergence']:.4f}")
    print(f"JS Divergence: {dist_metrics['js_divergence']:.4f}")
    print(f"TVD: {dist_metrics['tvd']:.4f}")
    print(f"EMD: {dist_metrics['emd']:.4f}")

    final_output.parent.mkdir(parents=True, exist_ok=True)
    with open(final_output, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "method": "split_persona",
                    "model": model_name,
                    "data_dir": str(data_dir_path),
                    "question_file": str(question_file_path),
                    "parts_file": str(parts_file_path),
                    "subset_code": subset_code,
                    "subset_label": subset_code_to_label(subset_code),
                    "subset_part_keys": subset_code_to_part_keys(subset_code),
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

    return {
        "subset_code": subset_code,
        "skipped": False,
        "output_file": str(final_output),
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


def run_baseline(
    data_dir: str,
    question_file: str,
    parts_file: str,
    output_file: str,
    max_samples: int,
    model_name: str,
    num_workers: int,
    subset: Optional[str],
    run_all_subsets: bool,
    include_full: bool,
    skip_existing: bool,
    progress_interval: int,
):
    if run_all_subsets or subset is None:
        subset_codes = get_subset_codes(include_full=include_full)
    else:
        subset_codes = [canonicalize_subset_mode(subset)]

    print(f"Target subsets: {subset_codes}")
    summary = []
    for subset_code in subset_codes:
        summary.append(
            run_single_subset(
                data_dir=data_dir,
                question_file=question_file,
                parts_file=parts_file,
                subset_code=subset_code,
                output_file=output_file,
                max_samples=max_samples,
                model_name=model_name,
                num_workers=num_workers,
                skip_existing=skip_existing,
                progress_interval=progress_interval,
            )
        )

    print("\n" + "=" * 80)
    print("All requested subsets finished")
    print("=" * 80)
    for item in summary:
        status = "skipped" if item.get("skipped") else "done"
        print(f"{item['subset_code']}: {status} -> {item['output_file']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_SPLIT_DATA_DIR))
    parser.add_argument("--question_file", type=str, default=str(DEFAULT_QUESTION_FILE))
    parser.add_argument("--parts_file", type=str, default=str(DEFAULT_PARTS_FILE))
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR / "baseline_split_persona_results.json"),
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"LLM model to use. Available: {', '.join(AVAILABLE_MODELS)}",
    )
    parser.add_argument("--num_workers", type=int, default=8, help="Number of parallel worker threads")
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Run one subset only, e.g. 1 / 24 / 134 / all",
    )
    parser.add_argument(
        "--run_all_subsets",
        action="store_true",
        help="Run all non-empty split-persona subsets. If --subset is omitted, this behavior is used by default.",
    )
    parser.add_argument(
        "--include_full",
        action="store_true",
        help="When running all subsets, also include 1234 (full four-part persona).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip subset runs whose output file already exists.",
    )
    parser.add_argument(
        "--progress_interval",
        type=int,
        default=100,
        help="Print one running progress line every N samples for each subset. Use 0 to disable.",
    )
    args = parser.parse_args()

    run_baseline(
        data_dir=args.data_dir,
        question_file=args.question_file,
        parts_file=args.parts_file,
        output_file=args.output,
        max_samples=args.max_samples,
        model_name=args.model,
        num_workers=args.num_workers,
        subset=args.subset,
        run_all_subsets=args.run_all_subsets,
        include_full=args.include_full,
        skip_existing=args.skip_existing,
        progress_interval=args.progress_interval,
    )
