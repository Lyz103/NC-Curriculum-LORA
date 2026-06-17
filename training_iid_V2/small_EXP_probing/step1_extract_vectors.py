#!/usr/bin/env python3
"""
Step 1: Extract hidden states from Qwen2.5-7B-Instruct for probing experiment.

4 prompt conditions:
  C_None  : question only
  C_Ctrl  : shuffled non-personal text (length-matched) + question
  C_LH    : life history + question
  C_LH+F  : life history + few-shot answers from training questions + question

Extracts all 29 layers (embedding + 28 transformer blocks) at the last token position.
Each condition is saved to its own npz file for easy partial resume.

Output files (per condition, per split):
  vectors/{cond}_train.npz  — arrays: H (N,29,3584 fp32), labels, resident_ids, question_ids
  vectors/{cond}_test.npz
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

CONDS = ["None", "Ctrl", "LH", "LHF"]


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def format_options(question: dict) -> str:
    return "\n".join(question["question_options"])


def build_messages_none(question: dict) -> list:
    system = "你是一个正在参与社区调查的居民。请回答以下社区调查问题。"
    user = (
        f"问题：{question['question_text']}\n"
        f"选项：\n{format_options(question)}\n\n"
        "请直接输出选项编号（如 0、1、2……），不要输出任何其他文字。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_messages_ctrl(ctrl_text: str, question: dict) -> list:
    system = (
        "你是一个正在参与社区调查的居民。你的个人档案如下：\n"
        f"{ctrl_text}\n\n"
        "请根据你的个人档案，回答以下社区调查问题。"
    )
    user = (
        f"问题：{question['question_text']}\n"
        f"选项：\n{format_options(question)}\n\n"
        "请直接输出选项编号（如 0、1、2……），不要输出任何其他文字。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_messages_lh(life_history: str, question: dict) -> list:
    system = (
        "你是一个正在参与社区调查的居民。你的个人档案如下：\n"
        f"{life_history}\n\n"
        "请根据你的个人档案，回答以下社区调查问题。"
    )
    user = (
        f"问题：{question['question_text']}\n"
        f"选项：\n{format_options(question)}\n\n"
        "请直接输出选项编号（如 0、1、2……），不要输出任何其他文字。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_messages_lhf(life_history: str, question: dict, fewshot_examples: str) -> list:
    system = (
        "你是一个正在参与社区调查的居民。你的个人档案如下：\n"
        f"{life_history}\n\n"
        "请根据你的个人档案，回答以下社区调查问题。"
    )
    user = (
        f"以下是你之前回答过的一些问题：\n{fewshot_examples}\n\n"
        f"现在请回答新问题：\n"
        f"问题：{question['question_text']}\n"
        f"选项：\n{format_options(question)}\n\n"
        "请直接输出选项编号（如 0、1、2……），不要输出任何其他文字。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------
# C_Ctrl text builder
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> list:
    parts = re.split(r'(?<=[。！？；\n])', text)
    return [p.strip() for p in parts if p.strip()]


def build_ctrl_text(user_id: int, lh_map: dict, tokenizer, seed: int = 42) -> str:
    target_text = lh_map[user_id]
    target_len = len(tokenizer.encode(target_text))

    rng = random.Random(seed + user_id)
    other_sentences = []
    for uid, lh in lh_map.items():
        if uid != user_id:
            other_sentences.extend(split_sentences(lh))
    rng.shuffle(other_sentences)

    result = ""
    for s in other_sentences:
        candidate = result + s
        if len(tokenizer.encode(candidate)) > target_len:
            break
        result = candidate

    return result if result else (other_sentences[0] if other_sentences else target_text)


# ---------------------------------------------------------------------------
# Few-shot example builder for C_LH+F
# ---------------------------------------------------------------------------

def build_fewshot_examples(user_id: int, train_questions: list,
                            answers_map: dict, questions_map: dict) -> str:
    lines = []
    for q in train_questions:
        qid = q["question_id"]
        if user_id in answers_map and qid in answers_map[user_id]:
            ans = answers_map[user_id][qid]
            lines.append(
                f"问题：{q['question_text']}\n"
                f"选项：\n{format_options(q)}\n"
                f"你的回答：{ans}"
            )
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Hidden state extraction
# ---------------------------------------------------------------------------

def extract_hidden_states(model, tokenizer, messages: list, device) -> np.ndarray:
    """Returns shape (29, 3584) float32."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    ids = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        out = model(**ids, output_hidden_states=True)

    last_pos = ids.input_ids.shape[1] - 1
    h_stack = torch.stack([hs[0, last_pos] for hs in out.hidden_states])  # (29, 3584)
    return h_stack.float().cpu().numpy()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str,
                        default="data")
    parser.add_argument("--output_dir", type=str,
                        default="vectors")
    parser.add_argument("--model_path", type=str,
                        default="local-model:Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--resume", action="store_true",
                        help="Skip (condition, split) pairs whose npz already exists")
    parser.add_argument("--cond", type=str, default=None,
                        choices=CONDS,
                        help="Only process this condition (default: all 4)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    with open(data_dir / "personas.json") as f:
        lh_list = json.load(f)
    with open(data_dir / "answers.json") as f:
        ans_list = json.load(f)
    with open(data_dir / "questions.json") as f:
        q_all = json.load(f)
    with open(data_dir / "train_questions.json") as f:
        train_questions = json.load(f)
    with open(data_dir / "test_questions.json") as f:
        test_questions = json.load(f)

    lh_map = {x["user_id"]: x["life_history"]
              for x in lh_list if x["life_history"].strip()}
    questions_map = {q["question_id"]: q for q in q_all}

    answers_map: dict = {}
    for a in ans_list:
        uid, qid, ans = a["user_id"], a["question_id"], a["answer"]
        answers_map.setdefault(uid, {})[qid] = ans

    valid_users = sorted(set(lh_map.keys()) & set(answers_map.keys()))
    print(f"Valid users: {len(valid_users)}")

    # Check which (cond, split) pairs still need processing
    conds_to_run = [args.cond] if args.cond else CONDS
    todo = []
    for split_name, questions in [("train", train_questions), ("test", test_questions)]:
        for cond in conds_to_run:
            out_path = output_dir / f"{cond}_{split_name}.npz"
            if args.resume and out_path.exists():
                print(f"  [skip] {out_path.name} already exists")
            else:
                todo.append((split_name, questions, cond, out_path))

    if not todo:
        print("All files exist, nothing to do (--resume).")
        return

    # ------------------------------------------------------------------
    # Load model (once, shared across all todo items)
    # ------------------------------------------------------------------
    print(f"\nLoading model from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        output_hidden_states=True,
    )
    model.eval()
    device = next(model.parameters()).device

    N_LAYERS = model.config.num_hidden_layers + 1  # +1 for embedding layer
    HIDDEN_DIM = model.config.hidden_size
    print(f"Model: {N_LAYERS} layers (incl. embedding), hidden_dim={HIDDEN_DIM}")

    # ------------------------------------------------------------------
    # Pre-build C_Ctrl texts and fewshot strings (reused across splits)
    # ------------------------------------------------------------------
    print("Building C_Ctrl texts ...")
    ctrl_texts = {uid: build_ctrl_text(uid, lh_map, tokenizer, seed=args.seed)
                  for uid in tqdm(valid_users, desc="C_Ctrl")}

    print("Building few-shot strings ...")
    fewshot_strings = {
        uid: build_fewshot_examples(uid, train_questions, answers_map, questions_map)
        for uid in valid_users
    }

    # ------------------------------------------------------------------
    # Build instance lists per split (shared across conditions)
    # ------------------------------------------------------------------
    split_instances: dict = {}
    for split_name, questions in [("train", train_questions), ("test", test_questions)]:
        instances = []
        for q in questions:
            qid = q["question_id"]
            for uid in valid_users:
                if qid in answers_map.get(uid, {}):
                    instances.append((uid, q, answers_map[uid][qid]))
        split_instances[split_name] = instances
        print(f"  {split_name}: {len(instances)} instances")

    # ------------------------------------------------------------------
    # Extract and save per (cond, split)
    # ------------------------------------------------------------------
    for split_name, questions, cond, out_path in todo:
        instances = split_instances[split_name]
        N = len(instances)
        print(f"\n=== [{cond}] {split_name} ({N} instances) → {out_path.name} ===")

        H = np.zeros((N, N_LAYERS, HIDDEN_DIM), dtype=np.float32)
        labels = np.zeros(N, dtype=np.int32)
        resident_ids = np.zeros(N, dtype=np.int32)
        question_ids = []

        for i, (uid, q, label) in enumerate(tqdm(instances, desc=f"{cond}/{split_name}")):
            labels[i] = label
            resident_ids[i] = uid
            question_ids.append(q["question_id"])

            if cond == "None":
                msgs = build_messages_none(q)
            elif cond == "Ctrl":
                msgs = build_messages_ctrl(ctrl_texts[uid], q)
            elif cond == "LH":
                msgs = build_messages_lh(lh_map[uid], q)
            else:  # LHF
                msgs = build_messages_lhf(lh_map[uid], q, fewshot_strings[uid])

            H[i] = extract_hidden_states(model, tokenizer, msgs, device)

            if (i + 1) % 200 == 0:
                torch.cuda.empty_cache()

        np.savez_compressed(
            out_path,
            H=H,
            labels=labels,
            resident_ids=resident_ids,
            question_ids=np.array(question_ids),
        )
        print(f"  Saved {out_path.name}  shape={H.shape}")
        torch.cuda.empty_cache()

    print("\nDone.")


if __name__ == "__main__":
    main()
