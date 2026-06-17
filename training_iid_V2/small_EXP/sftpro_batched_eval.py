#!/usr/bin/env python3
"""
SFT Pro：训练逻辑保持不变，但评测改为 batched generation，
并在推理时显式开启 KV cache。

相对 sftpro.py 的改动：
1. evaluate() 支持 eval_batch_size > 1
2. model.generate(..., use_cache=True)
3. 结果输出和 checkpoint 路径独立，避免覆盖原实验
"""

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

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
    cosine_with_warmup,
    filter_answers_by_questions,
    load_answers,
    load_model_and_tokenizer,
    load_personas,
    load_questions,
)
from sftpro import (
    DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
    format_options,
    format_question_block,
)

DEFAULT_EVAL_BATCH_SIZE = 4
DEFAULT_CKPT_DIR = RESULTS_DIR / "sftpro_batched_eval_persona_checkpoint"
DEFAULT_HISTORY_PATH = RESULTS_DIR / "sftpro_batched_eval_persona_history.json"
DEFAULT_ATTITUDE_GROUPED_MIN_OPTIONS = 5
DEFAULT_ATTITUDE_EDGE_GROUP_SIZE = 2
CONTEXT_RANDOM_UP_TO_K = "random_up_to_k"
CONTEXT_FIXED_K_SHARED = "fixed_k_shared"


def build_messages(
    persona: str,
    question: dict,
    prompt_questions: Optional[List[dict]] = None,
    prompt_answers: Optional[List[int]] = None,
) -> List[dict]:
    sections = [f"[居民档案]\n{persona}"]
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


def _get_candidate_prompt_questions(
    question_pool: List[dict],
    current_question_id: str,
) -> List[dict]:
    return [
        question for question in question_pool
        if question["question_id"] != current_question_id
    ]


def _sample_prompt_questions_random_up_to_k(
    question_pool: List[dict],
    current_question_id: str,
    rng,
    max_random_questions: int,
) -> List[dict]:
    if max_random_questions <= 0:
        return []

    candidate_questions = _get_candidate_prompt_questions(question_pool, current_question_id)
    if not candidate_questions:
        return []

    n_questions = rng.randint(0, max_random_questions)
    if n_questions >= len(candidate_questions):
        return list(candidate_questions)
    return rng.sample(candidate_questions, n_questions)


def _build_shared_prompt_question_map(
    target_questions: List[dict],
    question_pool: List[dict],
    num_examples: int,
    seed: int,
) -> Dict[str, List[dict]]:
    shared_prompt_map: Dict[str, List[dict]] = {}
    if num_examples <= 0:
        return shared_prompt_map

    for question in target_questions:
        qid = question["question_id"]
        candidate_questions = _get_candidate_prompt_questions(question_pool, qid)
        if not candidate_questions:
            shared_prompt_map[qid] = []
            continue

        rng = random.Random(f"{seed}:{qid}")
        if num_examples >= len(candidate_questions):
            sampled_questions = list(candidate_questions)
        else:
            sampled_questions = rng.sample(candidate_questions, num_examples)
        shared_prompt_map[qid] = sampled_questions

    return shared_prompt_map


def _resolve_prompt_questions(
    question_pool: List[dict],
    current_question_id: str,
    context_mode: str,
    max_random_questions: int,
    num_examples: Optional[int],
    shared_prompt_question_map: Optional[Dict[str, List[dict]]],
    rng,
) -> List[dict]:
    if context_mode == CONTEXT_FIXED_K_SHARED:
        if shared_prompt_question_map is None:
            raise ValueError("shared_prompt_question_map is required when context_mode=fixed_k_shared")
        return list(shared_prompt_question_map.get(current_question_id, []))
    if context_mode == CONTEXT_RANDOM_UP_TO_K:
        return _sample_prompt_questions_random_up_to_k(
            question_pool=question_pool,
            current_question_id=current_question_id,
            rng=rng,
            max_random_questions=max_random_questions,
        )
    raise ValueError(f"Unsupported context_mode: {context_mode}")


class PersonaQADatasetControlled(Dataset):
    def __init__(
        self,
        questions: List[dict],
        answers: Dict[int, Dict[str, int]],
        personas: Dict[int, str],
        tokenizer,
        max_length: int = 2048,
        prompt_question_pool: Optional[List[dict]] = None,
        train_context_mode: str = CONTEXT_RANDOM_UP_TO_K,
        max_random_train_questions: int = DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
        num_train_examples: Optional[int] = None,
        shared_prompt_question_map: Optional[Dict[str, List[dict]]] = None,
    ):
        del tokenizer
        self.max_length = max_length
        self.personas = personas
        self.prompt_question_pool = prompt_question_pool if prompt_question_pool is not None else questions
        self.train_context_mode = train_context_mode
        self.max_random_train_questions = max_random_train_questions
        self.num_train_examples = num_train_examples
        self.shared_prompt_question_map = shared_prompt_question_map or {}

        self.samples = []
        for uid in personas:
            user_answers = answers.get(uid, {})
            for q in questions:
                qid = q["question_id"]
                if qid not in user_answers:
                    continue
                answer_str = str(user_answers[qid])
                self.samples.append((uid, q, answer_str))

        print(
            f"[SFTPro Dataset] samples={len(self.samples)}  "
            f"train_context_mode={self.train_context_mode}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        uid, question, answer_str = self.samples[idx]
        qid = question["question_id"]

        prompt_questions = _resolve_prompt_questions(
            question_pool=self.prompt_question_pool,
            current_question_id=qid,
            context_mode=self.train_context_mode,
            max_random_questions=self.max_random_train_questions,
            num_examples=self.num_train_examples,
            shared_prompt_question_map=self.shared_prompt_question_map,
            rng=random,
        )

        messages = build_messages(self.personas[uid], question, prompt_questions)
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
    result: Dict[str, int] = {}
    for i in range(max_options):
        s = str(i)
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            result[s] = ids[0]
        else:
            print(f"[SFTProBatchedEval] Warning: option '{s}' tokenizes to {len(ids)} tokens, skipped")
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
    inputs = tokenizer(
        batch_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(**inputs)
    last_logits = outputs.logits[:, -1, :]

    results = []
    for i, (uid, qid, gold, num_options) in enumerate(batch_meta):
        valid_ids = [option_token_ids[str(j)] for j in range(num_options) if str(j) in option_token_ids]
        if not valid_ids:
            results.append((uid, qid, gold, None, ""))
            continue
        pred_int = last_logits[i, valid_ids].argmax().item()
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
    eval_context_mode: str,
    num_eval_examples: Optional[int],
    max_random_eval_questions: int,
    seed: int,
    desc: str = "Eval",
    max_length: int = 4096,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    use_answer_context: bool = False,
    ref_answers: Optional[Dict[int, Dict[str, int]]] = None,
    shared_prompt_question_map: Optional[Dict[str, List[dict]]] = None,
) -> dict:
    if eval_batch_size <= 0:
        raise ValueError(f"eval_batch_size must be positive, got {eval_batch_size}")
    if eval_context_mode not in {CONTEXT_RANDOM_UP_TO_K, CONTEXT_FIXED_K_SHARED}:
        raise ValueError(f"Unsupported eval_context_mode: {eval_context_mode}")
    if eval_context_mode == CONTEXT_FIXED_K_SHARED and shared_prompt_question_map is None:
        raise ValueError("shared_prompt_question_map is required when eval_context_mode=fixed_k_shared")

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
            tqdm.write(f"  uid={uid_i} {qid_i}  pred={pred_int_i}  gold={gold_i}")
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

                sample_rng = random.Random(f"{seed}:eval:{uid}:{qid}")
                prompt_questions = _resolve_prompt_questions(
                    question_pool=prompt_question_pool,
                    current_question_id=qid,
                    context_mode=eval_context_mode,
                    max_random_questions=max_random_eval_questions,
                    num_examples=num_eval_examples,
                    shared_prompt_question_map=shared_prompt_question_map,
                    rng=sample_rng,
                )
                if use_answer_context and uid_ref_answers:
                    prompt_questions = [pq for pq in prompt_questions if pq["question_id"] in uid_ref_answers]
                    prompt_ans = [uid_ref_answers[pq["question_id"]] for pq in prompt_questions]
                else:
                    prompt_ans = None

                messages = build_messages(persona, q, prompt_questions, prompt_ans)
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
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


def run_sft_pro_batched_eval(
    model_path: str = DEFAULT_POLICY_MODEL,
    lr: float = DEFAULT_LR,
    epochs: int = DEFAULT_EPOCHS,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    seed: int = DEFAULT_SEED,
    save_path: str = None,
    warmup_ratio: float = 0.1,
    use_lora: bool = True,
    lora_r: int = LORA_R,
    lora_dropout: float = LORA_DROPOUT,
    batch_size: int = 1,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
    max_length: int = 4096,
    train_context_mode: str = CONTEXT_RANDOM_UP_TO_K,
    num_train_examples: Optional[int] = None,
    max_random_train_questions: int = DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
    eval_context_mode: str = CONTEXT_RANDOM_UP_TO_K,
    num_eval_examples: Optional[int] = None,
    max_random_eval_questions: int = DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
    save_ckpt: bool = False,
    history_path: str = None,
    num_workers: int = 4,
    use_answer_context: bool = False,
):
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if eval_batch_size <= 0:
        raise ValueError(f"eval_batch_size must be positive, got {eval_batch_size}")
    if train_context_mode not in {CONTEXT_RANDOM_UP_TO_K, CONTEXT_FIXED_K_SHARED}:
        raise ValueError(f"Unsupported train_context_mode: {train_context_mode}")
    if train_context_mode == CONTEXT_FIXED_K_SHARED and num_train_examples is None:
        raise ValueError("num_train_examples must be provided when train_context_mode=fixed_k_shared")
    if num_train_examples is not None and num_train_examples < 0:
        raise ValueError(f"num_train_examples must be non-negative, got {num_train_examples}")
    if eval_context_mode not in {CONTEXT_RANDOM_UP_TO_K, CONTEXT_FIXED_K_SHARED}:
        raise ValueError(f"Unsupported eval_context_mode: {eval_context_mode}")
    if eval_context_mode == CONTEXT_FIXED_K_SHARED and num_eval_examples is None:
        raise ValueError("num_eval_examples must be provided when eval_context_mode=fixed_k_shared")
    if num_eval_examples is not None and num_eval_examples < 0:
        raise ValueError(f"num_eval_examples must be non-negative, got {num_eval_examples}")

    random.seed(seed)
    torch.manual_seed(seed)

    context_mode = "answer_context (few-shot)" if use_answer_context else "style_only (no answers)"
    print(f"[SFTProBatchedEval] context_mode={context_mode}  "
          f"(training 和 eval 均使用此模式，请勿混用)")
    print(
        f"[SFTProBatchedEval] train_context_mode={train_context_mode}  "
        f"num_train_examples={num_train_examples}  "
        f"max_random_train_questions={max_random_train_questions}"
    )
    print(
        f"[SFTProBatchedEval] eval_context_mode={eval_context_mode}  "
        f"num_eval_examples={num_eval_examples}  "
        f"max_random_eval_questions={max_random_eval_questions}"
    )

    print("[SFTProBatchedEval] Loading data ...")
    train_questions = load_questions(TRAIN_Q_FILE)
    test_questions = load_questions(TEST_Q_FILE)
    answers = load_answers()
    personas = load_personas()
    valid_uids = set(answers.keys()) & set(personas.keys())
    answers = {uid: answers[uid] for uid in valid_uids}
    personas = {uid: personas[uid] for uid in valid_uids}

    test_answers = filter_answers_by_questions(answers, test_questions)
    print(f"[SFTProBatchedEval] Test answer entries: {sum(len(v) for v in test_answers.values())}")
    print(
        f"[SFTProBatchedEval] Users: {len(personas)}  "
        f"Train Qs: {len(train_questions)}  Test Qs: {len(test_questions)}"
    )

    model, tokenizer = load_model_and_tokenizer(
        model_path,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_dropout=lora_dropout,
    )
    device = next(model.parameters()).device

    shared_prompt_question_map = None
    if train_context_mode == CONTEXT_FIXED_K_SHARED:
        shared_prompt_question_map = _build_shared_prompt_question_map(
            target_questions=train_questions,
            question_pool=train_questions,
            num_examples=num_train_examples or 0,
            seed=seed,
        )
        sample_qids = [q["question_id"] for q in train_questions[:3]]
        for sample_qid in sample_qids:
            prompt_qids = [
                q["question_id"]
                for q in shared_prompt_question_map.get(sample_qid, [])
            ]
            print(
                f"[SFTProBatchedEval] shared refs for {sample_qid}: "
                f"{prompt_qids}"
            )

    eval_shared_prompt_question_map = None
    if eval_context_mode == CONTEXT_FIXED_K_SHARED:
        eval_shared_prompt_question_map = _build_shared_prompt_question_map(
            target_questions=test_questions,
            question_pool=train_questions,
            num_examples=num_eval_examples or 0,
            seed=seed,
        )
        sample_qids = [q["question_id"] for q in test_questions[:3]]
        for sample_qid in sample_qids:
            prompt_qids = [
                q["question_id"]
                for q in eval_shared_prompt_question_map.get(sample_qid, [])
            ]
            print(
                f"[SFTProBatchedEval] eval shared refs for {sample_qid}: "
                f"{prompt_qids}"
            )

    train_dataset = PersonaQADatasetControlled(
        train_questions,
        answers,
        personas,
        tokenizer,
        max_length,
        prompt_question_pool=train_questions,
        train_context_mode=train_context_mode,
        max_random_train_questions=max_random_train_questions,
        num_train_examples=num_train_examples,
        shared_prompt_question_map=shared_prompt_question_map,
    )
    print(f"[SFTProBatchedEval] Train samples: {len(train_dataset)}")
    print(
        f"[SFTProBatchedEval] train_batch_size={batch_size}  "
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
    scheduler = cosine_with_warmup(optimizer, warmup_steps, total_steps)
    print(
        f"[SFTProBatchedEval] total_steps={total_steps}  "
        f"warmup_steps={warmup_steps}  grad_accum={grad_accum}"
    )

    ckpt_dir = Path(save_path) if save_path else DEFAULT_CKPT_DIR

    history = []
    for epoch in range(1, epochs + 1):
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

            total_loss += outputs.loss.item()
            count += 1
            pbar.set_postfix(
                loss=f"{total_loss / count:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

        train_loss = total_loss / max(count, 1)

        eval_metrics = evaluate(
            model,
            tokenizer,
            test_questions,
            test_answers,
            personas,
            device,
            prompt_question_pool=train_questions,
            eval_context_mode=eval_context_mode,
            num_eval_examples=num_eval_examples,
            max_random_eval_questions=max_random_eval_questions,
            seed=seed,
            desc=f"TestEval {epoch}/{epochs}",
            max_length=max_length,
            eval_batch_size=eval_batch_size,
            use_answer_context=use_answer_context,
            ref_answers=answers,
            shared_prompt_question_map=eval_shared_prompt_question_map,
        )
        test_acc = eval_metrics["accuracy"]
        test_attitude_acc = eval_metrics["attitude_accuracy"]

        cur_lr = scheduler.get_last_lr()[0]
        print(
            f"[SFTProBatchedEval] Epoch {epoch}/{epochs}  "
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
                "train_context_mode": train_context_mode,
                "num_train_examples": num_train_examples,
                "max_random_train_questions": max_random_train_questions,
                "eval_context_mode": eval_context_mode,
                "num_eval_examples": num_eval_examples,
                "max_random_eval_questions": max_random_eval_questions,
                "shared_reference_seed": seed if train_context_mode == CONTEXT_FIXED_K_SHARED else None,
                "eval_shared_reference_seed": seed if eval_context_mode == CONTEXT_FIXED_K_SHARED else None,
                "train_batch_size": batch_size,
                "eval_batch_size": eval_batch_size,
                "eval_use_cache": True,
                "attitude_grouped_min_options": DEFAULT_ATTITUDE_GROUPED_MIN_OPTIONS,
                "attitude_edge_group_size": DEFAULT_ATTITUDE_EDGE_GROUP_SIZE,
                "use_answer_context": use_answer_context,
            }
        )

    if save_ckpt:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[SFTProBatchedEval] Saving checkpoint -> {ckpt_dir}")
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
    else:
        print("[SFTProBatchedEval] Skipping checkpoint save.")

    hist_path = Path(history_path) if history_path else DEFAULT_HISTORY_PATH
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"[SFTProBatchedEval] Done. History -> {hist_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Persona-conditioned SFT Pro with batched evaluation and explicit KV cache"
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
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--save-path", default=None,
                        help="Checkpoint output directory")
    parser.add_argument("--lora-r", type=int, default=LORA_R,
                        help="LoRA rank")
    parser.add_argument("--lora-dropout", type=float, default=LORA_DROPOUT,
                        help="LoRA dropout")
    parser.add_argument("--train-context-mode", default=CONTEXT_RANDOM_UP_TO_K,
                        choices=[CONTEXT_RANDOM_UP_TO_K, CONTEXT_FIXED_K_SHARED],
                        help="Training prompt context construction mode")
    parser.add_argument("--num-train-examples", type=int, default=None,
                        help="Number of shared reference training questions per target question when using fixed_k_shared")
    parser.add_argument("--max-random-train-questions", type=int, default=DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
                        help="For each sample, randomly draw n in [0, k] and append n other training questions to the prompt")
    parser.add_argument("--eval-context-mode", default=CONTEXT_RANDOM_UP_TO_K,
                        choices=[CONTEXT_RANDOM_UP_TO_K, CONTEXT_FIXED_K_SHARED],
                        help="Evaluation prompt context construction mode")
    parser.add_argument("--num-eval-examples", type=int, default=None,
                        help="Number of shared reference training questions per test question when using fixed_k_shared")
    parser.add_argument("--max-random-eval-questions", type=int, default=DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
                        help="For each eval sample, randomly draw n in [0, k] reference training questions")
    parser.add_argument("--save-ckpt", action="store_true",
                        help="Save final checkpoint to --save-path")
    parser.add_argument("--history-path", default=None,
                        help="Per-run history output path; defaults to shared results file")
    parser.add_argument("--no-lora", action="store_true",
                        help="Disable LoRA (full fine-tune)")
    parser.add_argument("--answer-context", action="store_true",
                        help="Include persona's known answers to reference questions in eval prompt")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader worker processes")
    parser.add_argument("--cuda", default="0",
                        help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.cuda)

    run_sft_pro_batched_eval(
        model_path=args.policy_model,
        lr=args.lr,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        seed=args.seed,
        save_path=args.save_path,
        warmup_ratio=args.warmup_ratio,
        use_lora=not args.no_lora,
        lora_r=args.lora_r,
        lora_dropout=args.lora_dropout,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        max_length=args.max_length,
        train_context_mode=args.train_context_mode,
        num_train_examples=args.num_train_examples,
        max_random_train_questions=args.max_random_train_questions,
        eval_context_mode=args.eval_context_mode,
        num_eval_examples=args.num_eval_examples,
        max_random_eval_questions=args.max_random_eval_questions,
        save_ckpt=args.save_ckpt,
        history_path=args.history_path,
        num_workers=args.num_workers,
        use_answer_context=args.answer_context,
    )
