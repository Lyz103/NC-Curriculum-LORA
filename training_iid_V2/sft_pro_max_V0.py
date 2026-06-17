#!/usr/bin/env python3
"""
SFT Pro Max V0：在 SFT Pro 基础上加入课程学习。

训练阶段：
1. 不再为每条样本随机决定 shot 数
2. 每个样本先基于 seed 生成一个固定顺序的参考题列表
3. 按总 optimizer steps 从小到大增加参考题数量，形成 curriculum

评估阶段：
- 与 SFT Pro 保持一致，直接使用全部训练题（除当前题外）作为参考上下文
"""

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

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

DEFAULT_MAX_TRAIN_QUESTIONS = 10
DEFAULT_START_TRAIN_QUESTIONS = 1
DEFAULT_EVAL_BATCH_SIZE = 4
DEFAULT_CKPT_DIR = RESULTS_DIR / "sft_pro_max_V0_checkpoint"
DEFAULT_HISTORY_PATH = RESULTS_DIR / "sft_pro_max_V0_history.json"
DEFAULT_ATTITUDE_GROUPED_MIN_OPTIONS = 5
DEFAULT_ATTITUDE_EDGE_GROUP_SIZE = 2


def format_options(options: List[str]) -> str:
    return "\n".join(f"  {opt}" for opt in options)


def format_question_block(question: dict, title: str) -> str:
    return (
        f"[{title}] {question['question_text']}\n"
        f"选项：\n{format_options(question['question_options'])}"
    )


def build_messages(
    persona: str,
    question: dict,
    prompt_questions: Optional[List[dict]] = None,
) -> List[dict]:
    sections = [f"[居民档案]\n{persona}"]
    if prompt_questions:
        sampled_question_blocks = [
            format_question_block(sampled_question, f"参考问题{i}")
            for i, sampled_question in enumerate(prompt_questions, start=1)
        ]
        sections.append(
            "[参考问题]\n"
            "以下是训练集中的其他问题，仅作为当前问卷风格参考，不要回答这些参考问题。\n\n"
            + "\n\n".join(sampled_question_blocks)
        )
    sections.append(format_question_block(question, "当前问题"))
    user_content = "\n\n".join(sections)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_stable_prompt_order(
    question_pool: List[dict],
    current_question_id: str,
    uid: int,
    seed: int,
) -> List[dict]:
    candidate_questions = [
        question for question in question_pool
        if question["question_id"] != current_question_id
    ]
    rng = random.Random(f"{seed}:{uid}:{current_question_id}")
    ordered_questions = list(candidate_questions)
    rng.shuffle(ordered_questions)
    return ordered_questions


def curriculum_shots_for_update_step(
    update_step: int,
    total_update_steps: int,
    start_shots: int,
    max_shots: int,
) -> int:
    start_shots = max(0, start_shots)
    max_shots = max(0, max_shots)
    if max_shots < start_shots:
        max_shots = start_shots

    if total_update_steps <= 0:
        return start_shots

    progress = min(1.0, max(0.0, update_step / total_update_steps))
    shots = start_shots + int((max_shots - start_shots) * progress)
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
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.personas = personas
        self.prompt_question_pool = prompt_question_pool if prompt_question_pool is not None else questions
        self.curriculum_max_questions = max(0, curriculum_max_questions)
        self.current_prompt_questions = max(0, curriculum_start_questions)

        self.samples = []
        for uid in personas:
            user_answers = answers.get(uid, {})
            for q in questions:
                qid = q["question_id"]
                if qid not in user_answers:
                    continue
                answer_str = str(user_answers[qid])
                ordered_prompt_questions = build_stable_prompt_order(
                    self.prompt_question_pool,
                    qid,
                    uid,
                    seed,
                )
                self.samples.append((uid, q, answer_str, ordered_prompt_questions))

        print(f"[SFTProMaxV0 Dataset] samples={len(self.samples)}")

    def set_curriculum_shots(self, num_questions: int) -> None:
        self.current_prompt_questions = max(0, num_questions)
        print(f"[SFTProMaxV0 Dataset] current_prompt_questions={self.current_prompt_questions}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        uid, question, answer_str, ordered_prompt_questions = self.samples[idx]
        n_questions = min(
            self.current_prompt_questions,
            self.curriculum_max_questions,
            len(ordered_prompt_questions),
        )
        prompt_questions = ordered_prompt_questions[:n_questions]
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


def _flush_eval_batch(
    model,
    tokenizer,
    device,
    batch_prompts: List[str],
    batch_meta: List[tuple],
    max_new_tokens: int,
    max_length: int,
):
    inputs = tokenizer(
        batch_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    prompt_width = inputs["input_ids"].shape[1]
    generated_ids = output_ids[:, prompt_width:]
    pred_strs = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    results = []
    for (uid, qid, gold), pred_str in zip(batch_meta, pred_strs):
        pred_str = pred_str.strip()
        pred_int = _parse_prediction(pred_str)
        results.append((uid, qid, gold, pred_int, pred_str))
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
    max_new_tokens: int = 8,
    max_length: int = 4096,
    eval_batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
) -> dict:
    if eval_batch_size <= 0:
        raise ValueError(f"eval_batch_size must be positive, got {eval_batch_size}")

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
        model.config.use_cache = True

    try:
        for uid, persona in personas.items():
            user_answers = answers.get(uid, {})
            for q in questions:
                qid = q["question_id"]
                if qid not in user_answers:
                    continue

                prompt_questions = [
                    prompt_question
                    for prompt_question in prompt_question_pool
                    if prompt_question["question_id"] != qid
                ]
                messages = build_messages(persona, q, prompt_questions)
                prompt_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                batch_prompts.append(prompt_text)
                batch_meta.append((uid, qid, user_answers[qid]))

                if len(batch_prompts) < eval_batch_size:
                    continue

                batch_results = _flush_eval_batch(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    batch_prompts=batch_prompts,
                    batch_meta=batch_meta,
                    max_new_tokens=max_new_tokens,
                    max_length=max_length,
                )
                for uid_i, qid_i, gold_i, pred_int_i, pred_str_i in batch_results:
                    num_options_i = question_num_options[qid_i]
                    if pred_int_i is not None and pred_int_i == gold_i:
                        correct += 1
                    if _is_attitude_match(gold_i, pred_int_i, num_options_i):
                        attitude_correct += 1
                    total += 1
                    tqdm.write(
                        f"  uid={uid_i} {qid_i}  pred={pred_int_i}  "
                        f"gold={gold_i}  raw={pred_str_i!r}"
                    )
                    pbar.update(1)
                    pbar.set_postfix(
                        acc=f"{correct / total:.3f}" if total else "N/A",
                        attitude_acc=f"{attitude_correct / total:.3f}" if total else "N/A",
                    )
                batch_prompts.clear()
                batch_meta.clear()

        if batch_prompts:
            batch_results = _flush_eval_batch(
                model=model,
                tokenizer=tokenizer,
                device=device,
                batch_prompts=batch_prompts,
                batch_meta=batch_meta,
                max_new_tokens=max_new_tokens,
                max_length=max_length,
            )
            for uid_i, qid_i, gold_i, pred_int_i, pred_str_i in batch_results:
                num_options_i = question_num_options[qid_i]
                if pred_int_i is not None and pred_int_i == gold_i:
                    correct += 1
                if _is_attitude_match(gold_i, pred_int_i, num_options_i):
                    attitude_correct += 1
                total += 1
                tqdm.write(
                    f"  uid={uid_i} {qid_i}  pred={pred_int_i}  "
                    f"gold={gold_i}  raw={pred_str_i!r}"
                )
                pbar.update(1)
                pbar.set_postfix(
                    acc=f"{correct / total:.3f}" if total else "N/A",
                    attitude_acc=f"{attitude_correct / total:.3f}" if total else "N/A",
                )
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


def run_sft_pro_max_v0(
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
    curriculum_start_questions: int = DEFAULT_START_TRAIN_QUESTIONS,
    curriculum_max_questions: int = DEFAULT_MAX_TRAIN_QUESTIONS,
    save_ckpt: bool = False,
    history_path: str = None,
):
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if eval_batch_size <= 0:
        raise ValueError(f"eval_batch_size must be positive, got {eval_batch_size}")

    random.seed(seed)
    torch.manual_seed(seed)

    print("[SFTProMaxV0] Loading data ...")
    train_questions = load_questions(TRAIN_Q_FILE)
    test_questions = load_questions(TEST_Q_FILE)
    answers = load_answers()
    personas = load_personas()
    valid_uids = set(answers.keys()) & set(personas.keys())
    answers = {uid: answers[uid] for uid in valid_uids}
    personas = {uid: personas[uid] for uid in valid_uids}

    test_answers = filter_answers_by_questions(answers, test_questions)
    print(f"[SFTProMaxV0] Test answer entries: {sum(len(v) for v in test_answers.values())}")
    print(
        f"[SFTProMaxV0] Users: {len(personas)}  "
        f"Train Qs: {len(train_questions)}  Test Qs: {len(test_questions)}"
    )

    model, tokenizer = load_model_and_tokenizer(
        model_path,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_dropout=lora_dropout,
    )
    device = next(model.parameters()).device

    train_dataset = PersonaQADatasetProMax(
        train_questions,
        answers,
        personas,
        tokenizer,
        max_length=max_length,
        prompt_question_pool=train_questions,
        curriculum_start_questions=curriculum_start_questions,
        curriculum_max_questions=curriculum_max_questions,
        seed=seed,
    )
    print(f"[SFTProMaxV0] Train samples: {len(train_dataset)}")
    print(
        f"[SFTProMaxV0] train_batch_size={batch_size}  "
        f"eval_batch_size={eval_batch_size}"
    )

    make_batch = lambda batch: collate_fn(batch, tokenizer, max_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_batch,
    )

    optimizer = AdamW(model.parameters(), lr=lr)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = cosine_with_warmup(optimizer, warmup_steps, total_steps)
    print(
        f"[SFTProMaxV0] total_steps={total_steps}  "
        f"warmup_steps={warmup_steps}  grad_accum={grad_accum}"
    )

    ckpt_dir = Path(save_path) if save_path else DEFAULT_CKPT_DIR

    global_update_step = 0
    initial_shots = curriculum_shots_for_update_step(
        global_update_step,
        total_steps,
        curriculum_start_questions,
        curriculum_max_questions,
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
                )
                if next_shots != train_dataset.current_prompt_questions:
                    train_dataset.set_curriculum_shots(next_shots)

            total_loss += outputs.loss.item()
            count += 1
            pbar.set_postfix(
                loss=f"{total_loss / count:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
                shots=batch_shots,
            )

        train_loss = total_loss / max(count, 1)
        epoch_end_shots = train_dataset.current_prompt_questions

        eval_metrics = evaluate(
            model,
            tokenizer,
            test_questions,
            test_answers,
            personas,
            device,
            prompt_question_pool=train_questions,
            desc=f"TestEval {epoch}/{epochs}",
            max_length=max_length,
            eval_batch_size=eval_batch_size,
        )
        test_acc = eval_metrics["accuracy"]
        test_attitude_acc = eval_metrics["attitude_accuracy"]

        cur_lr = scheduler.get_last_lr()[0]
        print(
            f"[SFTProMaxV0] Epoch {epoch}/{epochs}  "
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
            }
        )

    if save_ckpt:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[SFTProMaxV0] Saving checkpoint -> {ckpt_dir}")
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
    else:
        print("[SFTProMaxV0] Skipping checkpoint save.")

    hist_path = Path(history_path) if history_path else DEFAULT_HISTORY_PATH
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"[SFTProMaxV0] Done. History -> {hist_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Persona-conditioned SFT Pro Max V0 with curriculum learning"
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
    parser.add_argument("--cuda", default="0", help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.cuda)

    run_sft_pro_max_v0(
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
        curriculum_start_questions=args.curriculum_start_questions,
        curriculum_max_questions=args.curriculum_max_questions,
        save_ckpt=args.save_ckpt,
        history_path=args.history_path,
    )
