#!/usr/bin/env python3
"""
SFT Pro Max V1：在 V0 基础上去掉固定参考题顺序，改为每次随机采样。

训练阶段：
1. 每个 __getitem__ 调用时，从候选题池随机采样 k 道参考题
2. k 随 optimizer steps 从 curriculum_start_questions 增大到 curriculum_max_questions
3. 不再预生成固定排列，保证 epoch 内和跨 epoch 的多样性

评估阶段：
- 与 SFT Pro 保持一致，直接使用全部训练题（除当前题外）作为参考上下文
"""

import argparse
import itertools
import json
import math
import multiprocessing
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

THIS_DIR = Path(__file__).resolve().parent
PARENT_DIR = THIS_DIR.parent
if str(PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(PARENT_DIR))

from sft import (
    DEFAULT_EPOCHS,
    DEFAULT_GRAD_ACCUM,
    DEFAULT_LR,
    DEFAULT_POLICY_MODEL,
    DEFAULT_SEED,
    LORA_DROPOUT,
    LORA_R,
    RESULTS_DIR,
    SYSTEM_PROMPT,
    TEST_Q_FILE,
    TRAIN_Q_FILE,
    collate_fn,
    filter_answers_by_questions,
    load_answers,
    load_model_and_tokenizer,
    load_personas,
    load_questions,
)

PERSONA_PARTS_FILE = THIS_DIR / "data" / "persona_parts.json"

DEFAULT_MAX_TRAIN_QUESTIONS = 10
DEFAULT_START_TRAIN_QUESTIONS = 1
DEFAULT_EVAL_BATCH_SIZE = 4
DEFAULT_CKPT_DIR = RESULTS_DIR / "sft_pro_max_V1_checkpoint"
DEFAULT_HISTORY_PATH = RESULTS_DIR / "sft_pro_max_V1_history.json"
DEFAULT_ATTITUDE_GROUPED_MIN_OPTIONS = 5
DEFAULT_ATTITUDE_EDGE_GROUP_SIZE = 2

PERSONA_MODE_RAW_FULL = "full"
PERSONA_MODE_NONE = "none"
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
PERSONA_SUBSET_MODE_CODES = [
    PERSONA_MODE_NONE,
    *[
        "".join(combo)
        for r in range(1, len(PERSONA_PART_ORDER) + 1)
        for combo in itertools.combinations(PERSONA_PART_DIGITS.keys(), r)
    ],
]
PERSONA_MODE_ALIASES = {
    "0": PERSONA_MODE_NONE,
    "empty": PERSONA_MODE_NONE,
    "no_persona": PERSONA_MODE_NONE,
    "null": PERSONA_MODE_NONE,
    "all": "1234",
    "parts_all": "1234",
    "part1": "1",
    "part2": "2",
    "part3": "3",
    "part4": "4",
}


def format_options(options: List[str]) -> str:
    return "\n".join(f"  {opt}" for opt in options)


def format_question_block(question: dict, title: str) -> str:
    return (
        f"[{title}] {question['question_text']}\n"
        f"选项：\n{format_options(question['question_options'])}"
    )


def normalize_eval_persona_part_mode(persona_part_mode: str) -> str:
    raw_mode = str(persona_part_mode).strip().lower()
    if not raw_mode:
        raise ValueError("persona_part_mode cannot be empty")
    if raw_mode == PERSONA_MODE_RAW_FULL:
        return PERSONA_MODE_RAW_FULL

    aliased = PERSONA_MODE_ALIASES.get(raw_mode, raw_mode)
    if aliased in PERSONA_SUBSET_MODE_CODES:
        return aliased

    compact = aliased
    for token in ("part", ",", "+", "_", "-", "/", " "):
        compact = compact.replace(token, "")

    if not compact:
        return PERSONA_MODE_NONE
    if any(ch not in PERSONA_PART_DIGITS for ch in compact):
        raise ValueError(
            f"Unsupported persona_part_mode: {persona_part_mode}. "
            "Expected `full`, `none`, `all`, or a subset like `13` / `1+3` / `part1,part3`."
        )

    seen = []
    for ch in compact:
        if ch not in seen:
            seen.append(ch)
    canonical = "".join(sorted(seen, key=int))
    if canonical not in PERSONA_SUBSET_MODE_CODES:
        raise ValueError(
            f"Unsupported persona_part_mode: {persona_part_mode}. "
            f"Supported subset modes: {PERSONA_SUBSET_MODE_CODES}"
        )
    return canonical


def normalize_eval_persona_part_modes(persona_part_modes: Optional[List[str]]) -> List[str]:
    if not persona_part_modes:
        return [PERSONA_MODE_RAW_FULL]

    normalized: List[str] = []
    seen = set()
    for mode in persona_part_modes:
        normalized_mode = normalize_eval_persona_part_mode(mode)
        if normalized_mode in seen:
            continue
        normalized.append(normalized_mode)
        seen.add(normalized_mode)
    return normalized or [PERSONA_MODE_RAW_FULL]


def eval_persona_mode_to_keys(persona_part_mode: str) -> List[str]:
    normalized = normalize_eval_persona_part_mode(persona_part_mode)
    if normalized in (PERSONA_MODE_RAW_FULL, PERSONA_MODE_NONE):
        return []
    return [PERSONA_PART_DIGITS[digit] for digit in normalized]


def format_eval_persona_from_parts(parts: Dict[str, str], persona_part_mode: str) -> str:
    selected_keys = eval_persona_mode_to_keys(persona_part_mode)
    sections = []
    for key in selected_keys:
        text = (parts.get(key) or "").strip()
        if not text:
            continue
        sections.append(f"[{PERSONA_PART_LABELS[key]}]\n{text}")
    return "\n\n".join(sections).strip()


def load_eval_personas(persona_part_mode: str = PERSONA_MODE_RAW_FULL) -> Dict[int, str]:
    persona_part_mode = normalize_eval_persona_part_mode(persona_part_mode)
    if not PERSONA_PARTS_FILE.exists():
        raise FileNotFoundError(
            f"Persona parts file not found: {PERSONA_PARTS_FILE}. "
            "Run split_life_histories_gpt41.py first."
        )

    with open(PERSONA_PARTS_FILE, encoding="utf-8") as f:
        raw = json.load(f)
    items = raw["items"] if isinstance(raw, dict) and "items" in raw else raw

    personas: Dict[int, str] = {}
    for item in items:
        uid = item["user_id"]
        if persona_part_mode == PERSONA_MODE_RAW_FULL:
            raw_life_history = (item.get("life_history") or "").strip()
            if raw_life_history:
                personas[uid] = raw_life_history
                continue

        parts = item.get("life_history_parts")
        if not parts:
            if persona_part_mode == PERSONA_MODE_RAW_FULL:
                personas[uid] = item["life_history"]
                continue
            raise ValueError(f"user_id={uid} missing life_history_parts in {PERSONA_PARTS_FILE}")
        personas[uid] = format_eval_persona_from_parts(parts, persona_part_mode)
    return personas


def build_messages(
    persona: str,
    question: dict,
    prompt_questions: Optional[List[dict]] = None,
    prompt_answers: Optional[List[int]] = None,
    include_persona: bool = True,
) -> List[dict]:
    sections = []
    if include_persona:
        sections.append(f"[居民档案]\n{persona}")
    if prompt_questions:
        has_answers = prompt_answers is not None and len(prompt_answers) == len(prompt_questions)
        if has_answers:
            blocks = [
                format_question_block(pq, f"参考问题{i}") + f"\n该居民的回答：{ans}"
                for i, (pq, ans) in enumerate(zip(prompt_questions, prompt_answers), start=1)
            ]
            sections.append(
                "[参考回答]\n"
                "以下是该居民对其他问题的已知回答，请参考这些信息预测当前问题。\n\n"
                + "\n\n".join(blocks)
            )
        else:
            blocks = [
                format_question_block(pq, f"参考问题{i}")
                for i, pq in enumerate(prompt_questions, start=1)
            ]
            sections.append(
                "[参考问题]\n"
                "以下是训练集中的其他问题，仅作为当前问卷风格参考，不要回答这些参考问题。\n\n"
                + "\n\n".join(blocks)
            )
    sections.append(format_question_block(question, "当前问题"))
    user_content = "\n\n".join(sections)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]



def curriculum_shots_for_update_step(
    update_step: int,
    total_update_steps: int,
    start_shots: int,
    max_shots: int,
    schedule: str = "linear",
    ramp_end_ratio: float = 0.5,
) -> int:
    """
    schedule:
      "linear" — 线性增长到最后一步（默认，原始行为）
      "sqrt"   — 开方加速，前半程就涨到约 70% max，更多时间在高 shots
      "ramp"   — 在 ramp_end_ratio × total_steps 处达到 max，之后保持
    ramp_end_ratio: 仅 schedule="ramp" 时有效，取值 (0, 1]
    """
    start_shots = max(0, start_shots)
    max_shots = max(0, max_shots)
    if max_shots < start_shots:
        max_shots = start_shots

    if total_update_steps <= 0:
        return start_shots

    progress = min(1.0, max(0.0, update_step / total_update_steps))

    if schedule == "sqrt":
        scaled = math.sqrt(progress)
    elif schedule == "ramp":
        ratio = max(1e-6, min(1.0, ramp_end_ratio))
        scaled = min(1.0, progress / ratio)
    else:  # "linear"
        scaled = progress

    shots = start_shots + int((max_shots - start_shots) * scaled)
    return min(max_shots, shots)


class PersonaQADatasetProMax(Dataset):
    def __init__(
        self,
        questions: List[dict],
        answers: Dict[int, Dict[str, int]],
        personas: Dict[int, str],
        tokenizer,
        max_length: int = 2048,
        prompt_question_pool: Optional[List[dict]] = None,
        curriculum_start_questions: int = DEFAULT_START_TRAIN_QUESTIONS,
        curriculum_max_questions: int = DEFAULT_MAX_TRAIN_QUESTIONS,
        seed: int = DEFAULT_SEED,
        use_answer_context: bool = False,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.personas = personas
        self.prompt_question_pool = prompt_question_pool if prompt_question_pool is not None else questions
        self.curriculum_max_questions = max(0, curriculum_max_questions)
        self._current_prompt_questions = multiprocessing.Value('i', max(0, curriculum_start_questions))
        self.use_answer_context = use_answer_context
        self._answers = answers

        # 预建候选题索引：每道题对应可用的参考题列表（排除自身）
        self._candidates: Dict[str, List[dict]] = {}
        for q in questions:
            qid = q["question_id"]
            self._candidates[qid] = [
                pq for pq in self.prompt_question_pool if pq["question_id"] != qid
            ]

        self.samples = []
        for uid in personas:
            user_answers = answers.get(uid, {})
            for q in questions:
                qid = q["question_id"]
                if qid not in user_answers:
                    continue
                answer_str = str(user_answers[qid])
                self.samples.append((uid, q, answer_str))

        print(f"[SFTProMaxV1 Dataset] samples={len(self.samples)}")

    @property
    def current_prompt_questions(self) -> int:
        return self._current_prompt_questions.value

    def set_curriculum_shots(self, num_questions: int) -> None:
        with self._current_prompt_questions.get_lock():
            self._current_prompt_questions.value = max(0, num_questions)
        print(f"[SFTProMaxV1 Dataset] current_prompt_questions={self._current_prompt_questions.value}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        uid, question, answer_str = self.samples[idx]
        qid = question["question_id"]
        candidates = self._candidates[qid]
        k = min(self.current_prompt_questions, self.curriculum_max_questions, len(candidates))

        if k > 0 and self.use_answer_context:
            user_answers = self._answers.get(uid, {})
            valid = [pq for pq in candidates if pq["question_id"] in user_answers]
            k = min(k, len(valid))
            prompt_questions = random.sample(valid, k) if k > 0 else []
            prompt_answers = [user_answers[pq["question_id"]] for pq in prompt_questions]
        elif k > 0:
            prompt_questions = random.sample(candidates, k)
            prompt_answers = None
        else:
            prompt_questions = []
            prompt_answers = None

        messages = build_messages(self.personas[uid], question, prompt_questions, prompt_answers)
        return messages, answer_str


def _parse_prediction(pred_str: str) -> Optional[int]:
    for token in pred_str.split():
        if token.isdigit():
            return int(token)
    return None


def _is_attitude_match(
    gold: int,
    pred: Optional[int],
    num_options: int,
    grouped_min_options: int = DEFAULT_ATTITUDE_GROUPED_MIN_OPTIONS,
    edge_group_size: int = DEFAULT_ATTITUDE_EDGE_GROUP_SIZE,
) -> bool:
    if pred is None:
        return False
    if pred == gold:
        return True
    if num_options < grouped_min_options:
        return False
    if edge_group_size <= 0 or num_options < edge_group_size * 2:
        return False

    first_group = set(range(edge_group_size))
    last_group = set(range(num_options - edge_group_size, num_options))
    if gold in first_group and pred in first_group:
        return True
    if gold in last_group and pred in last_group:
        return True
    return False


def _build_option_token_ids(tokenizer, max_options: int = 10) -> Dict[str, int]:
    """预计算每个选项数字字符串对应的单 token id（多 token 的跳过）。"""
    result: Dict[str, int] = {}
    for i in range(max_options):
        s = str(i)
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            result[s] = ids[0]
        else:
            print(f"[SFTProMaxV1] Warning: option '{s}' tokenizes to {len(ids)} tokens, skipped in logits eval")
    return result


def _flush_eval_batch(
    model,
    tokenizer,
    device,
    batch_prompts: List[str],
    batch_meta: List[tuple],
    max_length: int,
    option_token_ids: Dict[str, int],
):
    """一次 forward，取最后位置 logits 做 argmax，无需 generate。"""
    inputs = tokenizer(
        batch_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(**inputs)
    last_logits = outputs.logits[:, -1, :]  # (B, vocab_size)

    results = []
    for i, (uid, qid, gold, num_options) in enumerate(batch_meta):
        valid_options = [j for j in range(num_options) if str(j) in option_token_ids]
        valid_ids = [option_token_ids[str(j)] for j in valid_options]
        if not valid_ids:
            results.append((uid, qid, gold, None, ""))
            continue
        local_idx = last_logits[i, valid_ids].argmax().item()
        pred_int = valid_options[local_idx]
        results.append((uid, qid, gold, pred_int, str(pred_int)))
    return results


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    questions: List[dict],
    answers: Dict[int, Dict[str, int]],
    personas: Dict[int, str],
    device,
    prompt_question_pool: List[dict],
    desc: str = "Eval",
    max_length: int = 4096,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    use_answer_context: bool = False,
    ref_answers: Optional[Dict[int, Dict[str, int]]] = None,
) -> dict:
    if eval_batch_size <= 0:
        raise ValueError(f"eval_batch_size must be positive, got {eval_batch_size}")

    option_token_ids = _build_option_token_ids(tokenizer)
    model.eval()
    correct = 0
    attitude_correct = 0
    total = 0
    total_examples = sum(len(user_answers) for user_answers in answers.values())
    question_num_options = {
        question["question_id"]: len(question["question_options"])
        for question in questions
    }
    pbar = tqdm(total=total_examples, desc=desc, dynamic_ncols=True)

    batch_prompts: List[str] = []
    batch_meta: List[tuple] = []

    prev_padding_side = tokenizer.padding_side
    prev_use_cache = getattr(model.config, "use_cache", None)
    tokenizer.padding_side = "left"
    if prev_use_cache is not None:
        model.config.use_cache = False  # 单次 forward 不需要 KV cache

    def _accumulate(batch_results):
        nonlocal correct, attitude_correct, total
        for uid_i, qid_i, gold_i, pred_int_i, pred_str_i in batch_results:
            num_options_i = question_num_options[qid_i]
            if pred_int_i is not None and pred_int_i == gold_i:
                correct += 1
            if _is_attitude_match(gold_i, pred_int_i, num_options_i):
                attitude_correct += 1
            total += 1
            tqdm.write(
                f"  uid={uid_i} {qid_i}  pred={pred_int_i}  gold={gold_i}"
            )
            pbar.update(1)
            pbar.set_postfix(
                acc=f"{correct / total:.3f}" if total else "N/A",
                attitude_acc=f"{attitude_correct / total:.3f}" if total else "N/A",
            )

    try:
        for uid, persona in personas.items():
            user_answers = answers.get(uid, {})
            uid_ref_answers = ref_answers.get(uid, {}) if ref_answers else {}
            for q in questions:
                qid = q["question_id"]
                if qid not in user_answers:
                    continue

                prompt_questions = [
                    pq for pq in prompt_question_pool if pq["question_id"] != qid
                ]
                if use_answer_context and uid_ref_answers:
                    prompt_questions = [pq for pq in prompt_questions if pq["question_id"] in uid_ref_answers]
                    prompt_ans = [uid_ref_answers[pq["question_id"]] for pq in prompt_questions]
                else:
                    prompt_ans = None

                messages = build_messages(
                    persona,
                    q,
                    prompt_questions,
                    prompt_ans,
                    include_persona=bool(persona.strip()),
                )
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                batch_prompts.append(prompt_text)
                batch_meta.append((uid, qid, user_answers[qid], len(q["question_options"])))

                if len(batch_prompts) < eval_batch_size:
                    continue

                _accumulate(_flush_eval_batch(
                    model=model, tokenizer=tokenizer, device=device,
                    batch_prompts=batch_prompts, batch_meta=batch_meta,
                    max_length=max_length, option_token_ids=option_token_ids,
                ))
                batch_prompts.clear()
                batch_meta.clear()

        if batch_prompts:
            _accumulate(_flush_eval_batch(
                model=model, tokenizer=tokenizer, device=device,
                batch_prompts=batch_prompts, batch_meta=batch_meta,
                max_length=max_length, option_token_ids=option_token_ids,
            ))
    finally:
        tokenizer.padding_side = prev_padding_side
        if prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        pbar.close()

    return {
        "accuracy": correct / total if total else 0.0,
        "attitude_accuracy": attitude_correct / total if total else 0.0,
        "correct": correct,
        "attitude_correct": attitude_correct,
        "total": total,
    }


def run_sft_pro_max_v1(
    model_path: str = DEFAULT_POLICY_MODEL,
    lr: float = DEFAULT_LR,
    epochs: int = DEFAULT_EPOCHS,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    seed: int = DEFAULT_SEED,
    save_path: str = None,
    use_lora: bool = True,
    lora_r: int = LORA_R,
    lora_dropout: float = LORA_DROPOUT,
    batch_size: int = 1,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_length: int = 4096,
    curriculum_start_questions: int = DEFAULT_START_TRAIN_QUESTIONS,
    curriculum_max_questions: int = DEFAULT_MAX_TRAIN_QUESTIONS,
    save_ckpt: bool = False,
    history_path: str = None,
    warmup_ratio: float = 0.1,
    num_workers: int = 4,
    use_answer_context: bool = False,
    curriculum_schedule: str = "linear",
    curriculum_ramp_end_ratio: float = 0.5,
    eval_persona_part_mode: str = PERSONA_MODE_RAW_FULL,
    eval_persona_part_modes: Optional[List[str]] = None,
):
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if eval_batch_size <= 0:
        raise ValueError(f"eval_batch_size must be positive, got {eval_batch_size}")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 训练和评估必须使用相同的 context 模式
    context_mode = "answer_context (few-shot)" if use_answer_context else "style_only (no answers)"
    print(f"[SFTProMaxV1] context_mode={context_mode}  "
          f"(training 和 eval 均使用此模式，请勿混用)")
    print(f"[SFTProMaxV1] curriculum_schedule={curriculum_schedule}  "
          f"ramp_end_ratio={curriculum_ramp_end_ratio}")

    print("[SFTProMaxV1] Loading data ...")
    train_questions = load_questions(TRAIN_Q_FILE)
    test_questions = load_questions(TEST_Q_FILE)
    answers = load_answers()
    # Training stays on the original full persona source; eval-only persona-part
    # interventions must not change the training distribution.
    train_personas = load_personas()
    if eval_persona_part_modes:
        normalized_eval_modes = normalize_eval_persona_part_modes(eval_persona_part_modes)
        if len(normalized_eval_modes) != 1:
            raise ValueError(
                "This script supports exactly one eval persona part mode per run. "
                "Use run_sft_pro_max_V1_persona_parts.sh to launch multiple runs."
            )
        eval_persona_part_mode = normalized_eval_modes[0]
    else:
        eval_persona_part_mode = normalize_eval_persona_part_mode(eval_persona_part_mode)
    eval_personas = load_eval_personas(eval_persona_part_mode)
    valid_uids = set(answers.keys()) & set(train_personas.keys()) & set(eval_personas.keys())
    answers = {uid: answers[uid] for uid in valid_uids}
    train_personas = {uid: train_personas[uid] for uid in valid_uids}
    eval_personas = {uid: eval_personas[uid] for uid in valid_uids}

    test_answers = filter_answers_by_questions(answers, test_questions)
    print(f"[SFTProMaxV1] Test answer entries: {sum(len(v) for v in test_answers.values())}")
    print(f"[SFTProMaxV1] eval_persona_part_mode={eval_persona_part_mode}")
    print(f"[SFTProMaxV1] persona_parts_file={PERSONA_PARTS_FILE}")
    print(
        f"[SFTProMaxV1] Users: {len(train_personas)}  "
        f"Train Qs: {len(train_questions)}  Test Qs: {len(test_questions)}"
    )

    model, tokenizer = load_model_and_tokenizer(
        model_path,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_dropout=lora_dropout,
    )
    device = next(model.parameters()).device

    # Keep training inputs fixed to the full-persona training set.
    train_dataset = PersonaQADatasetProMax(
        train_questions,
        answers,
        train_personas,
        tokenizer,
        max_length=max_length,
        prompt_question_pool=train_questions,
        curriculum_start_questions=curriculum_start_questions,
        curriculum_max_questions=curriculum_max_questions,
        use_answer_context=use_answer_context,
    )
    print(f"[SFTProMaxV1] Train samples: {len(train_dataset)}")
    print(
        f"[SFTProMaxV1] train_batch_size={batch_size}  "
        f"eval_batch_size={eval_batch_size}"
    )

    make_batch = lambda batch: collate_fn(batch, tokenizer, max_length)

    def worker_init_fn(worker_id: int) -> None:
        random.seed(seed + worker_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_batch,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        persistent_workers=(num_workers > 0),
    )

    optimizer = AdamW(model.parameters(), lr=lr)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    print(
        f"[SFTProMaxV1] total_steps={total_steps}  "
        f"warmup_steps={warmup_steps}  lr={lr:.2e}  grad_accum={grad_accum}"
    )

    ckpt_dir = Path(save_path) if save_path else DEFAULT_CKPT_DIR

    global_update_step = 0
    initial_shots = curriculum_shots_for_update_step(
        global_update_step,
        total_steps,
        curriculum_start_questions,
        curriculum_max_questions,
        schedule=curriculum_schedule,
        ramp_end_ratio=curriculum_ramp_end_ratio,
    )
    train_dataset.set_curriculum_shots(initial_shots)

    history = []
    for epoch in range(1, epochs + 1):
        epoch_start_shots = train_dataset.current_prompt_questions

        model.train()
        total_loss = 0.0
        count = 0
        optimizer.zero_grad()

        pbar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch}/{epochs}",
            dynamic_ncols=True,
        )
        for step, batch in pbar:
            batch_shots = train_dataset.current_prompt_questions
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    labels=labels,
                )
            loss = outputs.loss / grad_accum
            loss.backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_update_step += 1

                next_shots = curriculum_shots_for_update_step(
                    global_update_step,
                    total_steps,
                    curriculum_start_questions,
                    curriculum_max_questions,
                    schedule=curriculum_schedule,
                    ramp_end_ratio=curriculum_ramp_end_ratio,
                )
                if next_shots != train_dataset.current_prompt_questions:
                    train_dataset.set_curriculum_shots(next_shots)

            total_loss += outputs.loss.item()
            count += 1
            cur_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix(
                loss=f"{total_loss / count:.4f}",
                lr=f"{cur_lr:.2e}",
                shots=batch_shots,
            )

        train_loss = total_loss / max(count, 1)
        epoch_end_shots = train_dataset.current_prompt_questions
        cur_lr = scheduler.get_last_lr()[0]

        # Evaluation uses the separate eval_personas path so persona-part
        # interventions can be applied at test time without touching training.
        eval_metrics = evaluate(
            model,
            tokenizer,
            test_questions,
            test_answers,
            eval_personas,
            device,
            prompt_question_pool=train_questions,
            desc=f"TestEval[{eval_persona_part_mode}] {epoch}/{epochs}",
            max_length=max_length,
            eval_batch_size=eval_batch_size,
            use_answer_context=use_answer_context,
            ref_answers=answers,
        )
        test_acc = eval_metrics["accuracy"]
        test_attitude_acc = eval_metrics["attitude_accuracy"]

        print(
            f"[SFTProMaxV1] Epoch {epoch}/{epochs}  "
            f"curriculum_shots_start={epoch_start_shots}  "
            f"curriculum_shots_end={epoch_end_shots}  "
            f"train_loss={train_loss:.4f}  "
            f"test_acc={test_acc:.4f}  "
            f"test_attitude_acc={test_attitude_acc:.4f}  "
            f"lr={cur_lr:.2e}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "test_acc": test_acc,
                "test_attitude_acc": test_attitude_acc,
                "test_correct": eval_metrics["correct"],
                "test_attitude_correct": eval_metrics["attitude_correct"],
                "test_total": eval_metrics["total"],
                "lr": cur_lr,
                "lora_r": lora_r,
                "lora_dropout": lora_dropout,
                "curriculum_start_questions": curriculum_start_questions,
                "curriculum_max_questions": curriculum_max_questions,
                "train_batch_size": batch_size,
                "eval_batch_size": eval_batch_size,
                "eval_use_cache": True,
                "attitude_grouped_min_options": DEFAULT_ATTITUDE_GROUPED_MIN_OPTIONS,
                "attitude_edge_group_size": DEFAULT_ATTITUDE_EDGE_GROUP_SIZE,
                "curriculum_shots": epoch_end_shots,
                "curriculum_shots_start": epoch_start_shots,
                "curriculum_shots_end": epoch_end_shots,
                "global_update_step": global_update_step,
                "use_answer_context": use_answer_context,
                "curriculum_schedule": curriculum_schedule,
                "curriculum_ramp_end_ratio": curriculum_ramp_end_ratio,
                "eval_persona_part_mode": eval_persona_part_mode,
                "persona_parts_file": str(PERSONA_PARTS_FILE),
            }
        )

    if save_ckpt:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[SFTProMaxV1] Saving checkpoint -> {ckpt_dir}")
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
    else:
        print("[SFTProMaxV1] Skipping checkpoint save.")

    hist_path = Path(history_path) if history_path else DEFAULT_HISTORY_PATH
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"[SFTProMaxV1] Done. History -> {hist_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Persona-conditioned SFT Pro Max V1 with curriculum learning and random sampling"
    )
    parser.add_argument("--policy-model", default=DEFAULT_POLICY_MODEL, help="Base model path")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM,
                        help="Gradient accumulation steps")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE,
                        help="Evaluation batch size for batched generation; reduce if OOM")
    parser.add_argument("--max-length", type=int, default=2048,
                        help="Max tokenized sequence length")
    parser.add_argument("--warmup-ratio", type=float, default=0.1,
                        help="Fraction of total steps used for LR warmup (cosine schedule)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--save-path", default=None, help="Checkpoint output directory")
    parser.add_argument("--lora-r", type=int, default=LORA_R, help="LoRA rank")
    parser.add_argument("--lora-dropout", type=float, default=LORA_DROPOUT, help="LoRA dropout")
    parser.add_argument("--curriculum-start-questions", type=int, default=DEFAULT_START_TRAIN_QUESTIONS,
                        help="Initial number of reference training questions at the first epoch")
    parser.add_argument("--curriculum-max-questions", type=int, default=DEFAULT_MAX_TRAIN_QUESTIONS,
                        help="Maximum number of reference training questions reached at the final epoch")
    parser.add_argument("--save-ckpt", action="store_true", help="Save final checkpoint to --save-path")
    parser.add_argument("--history-path", default=None,
                        help="Per-run history output path; defaults to shared results file")
    parser.add_argument("--no-lora", action="store_true", help="Disable LoRA (full fine-tune)")
    parser.add_argument("--answer-context", action="store_true",
                        help="Include persona's known answers to reference questions (few-shot in-context)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader worker processes for data loading")
    parser.add_argument("--curriculum-schedule", default="linear",
                        choices=["linear", "sqrt", "ramp"],
                        help="Curriculum shot schedule: linear / sqrt (faster ramp) / ramp (reach max at ramp-end-ratio then hold)")
    parser.add_argument("--curriculum-ramp-end-ratio", type=float, default=0.5,
                        help="Fraction of total steps at which 'ramp' schedule reaches max shots (default 0.5)")
    parser.add_argument(
        "--eval-persona-part-mode",
        default=PERSONA_MODE_RAW_FULL,
        help="Persona content used only in evaluation: full / none / 1 / 12 / 1234 / all.",
    )
    parser.add_argument(
        "--eval-persona-part-modes",
        nargs="+",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--cuda", default="0", help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.cuda)

    run_sft_pro_max_v1(
        model_path=args.policy_model,
        lr=args.lr,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        seed=args.seed,
        save_path=args.save_path,
        use_lora=not args.no_lora,
        lora_r=args.lora_r,
        lora_dropout=args.lora_dropout,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        max_length=args.max_length,
        curriculum_start_questions=args.curriculum_start_questions,
        curriculum_max_questions=args.curriculum_max_questions,
        save_ckpt=args.save_ckpt,
        history_path=args.history_path,
        warmup_ratio=args.warmup_ratio,
        num_workers=args.num_workers,
        use_answer_context=args.answer_context,
        curriculum_schedule=args.curriculum_schedule,
        curriculum_ramp_end_ratio=args.curriculum_ramp_end_ratio,
        eval_persona_part_mode=args.eval_persona_part_mode,
        eval_persona_part_modes=args.eval_persona_part_modes,
    )
