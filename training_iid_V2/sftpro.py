#!/usr/bin/env python3
"""
SFT Pro：在当前问题前，随机插入 0-10 个训练集里的其他问题作为 prompt 上下文。

规则：
1. 每条样本先随机采样一个 n，范围 [0, 10]
2. 再从训练集里随机抽取 n 个问题放进 prompt
3. 不允许放入当前训练问题
4. 如果候选问题数量不足 n，则放入全部候选问题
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
    load_model_and_tokenizer,
    load_personas,
    load_questions,
    load_answers,
)

DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS = 10
DEFAULT_CKPT_DIR = RESULTS_DIR / "sftpro_persona_checkpoint"


def format_options(options: List[str]) -> str:
    return "\n".join(f"  {opt}" for opt in options)


def format_question_block(question: dict, title: str) -> str:
    return (
        f"[{title}] {question['question_text']}\n"
        f"选项：\n{format_options(question['question_options'])}"
    )


def sample_prompt_questions(
    question_pool: List[dict],
    current_question_id: str,
    rng,
    max_random_questions: int,
) -> List[dict]:
    if max_random_questions <= 0:
        return []

    candidate_questions = [
        question for question in question_pool
        if question["question_id"] != current_question_id
    ]
    if not candidate_questions:
        return []

    n_questions = rng.randint(0, max_random_questions)
    if n_questions >= len(candidate_questions):
        return list(candidate_questions)
    return rng.sample(candidate_questions, n_questions)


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
            "[随机参考问题]\n"
            "以下是训练集中的其他问题，仅作为当前问卷风格参考，不要回答这些参考问题。\n\n"
            + "\n\n".join(sampled_question_blocks)
        )
    sections.append(format_question_block(question, "当前问题"))
    user_content = "\n\n".join(sections)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class PersonaQADatasetPro(Dataset):
    def __init__(
        self,
        questions: List[dict],
        answers: Dict[int, Dict[str, int]],
        personas: Dict[int, str],
        tokenizer,
        max_length: int = 2048,
        prompt_question_pool: Optional[List[dict]] = None,
        max_random_train_questions: int = DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.personas = personas
        self.prompt_question_pool = prompt_question_pool if prompt_question_pool is not None else questions
        self.max_random_train_questions = max_random_train_questions

        self.samples = []
        for uid in personas:
            user_answers = answers.get(uid, {})
            for q in questions:
                qid = q["question_id"]
                if qid not in user_answers:
                    continue
                answer_str = str(user_answers[qid])
                self.samples.append((uid, q, answer_str))

        print(f"[SFTPro Dataset] samples={len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        uid, question, answer_str = self.samples[idx]
        prompt_questions = sample_prompt_questions(
            self.prompt_question_pool,
            question["question_id"],
            random,
            self.max_random_train_questions,
        )
        messages = build_messages(self.personas[uid], question, prompt_questions)
        return messages, answer_str


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    questions: List[dict],
    answers: Dict[int, Dict[str, int]],
    personas: Dict[int, str],
    device,
    prompt_question_pool: List[dict],
    max_random_train_questions: int,
    seed: int,
    desc: str = "Eval",
    max_new_tokens: int = 8,
    max_length: int = 4096,
) -> float:
    model.eval()
    correct = 0
    total = 0
    pbar = tqdm(personas.items(), desc=desc, dynamic_ncols=True)
    for uid, persona in pbar:
        user_answers = answers.get(uid, {})
        for q in questions:
            qid = q["question_id"]
            if qid not in user_answers:
                continue
            # Test prompts always include all training questions as reference context.
            prompt_questions = [
                prompt_question
                for prompt_question in prompt_question_pool
                if prompt_question["question_id"] != qid
            ]
            messages = build_messages(persona, q, prompt_questions)
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(device)
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            generated = output_ids[0, inputs["input_ids"].shape[1]:]
            pred_str = tokenizer.decode(generated, skip_special_tokens=True).strip()
            pred_int = None
            for token in pred_str.split():
                if token.isdigit():
                    pred_int = int(token)
                    break
            if pred_int is not None and pred_int == user_answers[qid]:
                correct += 1
            tqdm.write(f"  uid={uid} {qid}  pred={pred_int}  gold={user_answers[qid]}  raw={pred_str!r}")
            total += 1
            pbar.set_postfix(acc=f"{correct/total:.3f}" if total else "N/A")
    return correct / total if total else 0.0


def run_sft_pro(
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
    max_length: int = 4096,
    max_random_train_questions: int = DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
    save_ckpt: bool = False,
):
    random.seed(seed)
    torch.manual_seed(seed)

    print("[SFTPro] Loading data ...")
    train_questions = load_questions(TRAIN_Q_FILE)
    test_questions = load_questions(TEST_Q_FILE)
    answers = load_answers()
    personas = load_personas()
    valid_uids = set(answers.keys()) & set(personas.keys())
    answers = {uid: answers[uid] for uid in valid_uids}
    personas = {uid: personas[uid] for uid in valid_uids}

    test_answers = filter_answers_by_questions(answers, test_questions)
    print(f"[SFTPro] Test answer entries: {sum(len(v) for v in test_answers.values())}")
    print(f"[SFTPro] Users: {len(personas)}  Train Qs: {len(train_questions)}  Test Qs: {len(test_questions)}")

    model, tokenizer = load_model_and_tokenizer(
        model_path, use_lora=use_lora, lora_r=lora_r, lora_dropout=lora_dropout
    )
    device = next(model.parameters()).device

    train_dataset = PersonaQADatasetPro(
        train_questions,
        answers,
        personas,
        tokenizer,
        max_length,
        prompt_question_pool=train_questions,
        max_random_train_questions=max_random_train_questions,
    )
    print(f"[SFTPro] Train samples: {len(train_dataset)}")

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
    print(f"[SFTPro] total_steps={total_steps}  warmup_steps={warmup_steps}  grad_accum={grad_accum}")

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

            outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = outputs.loss / grad_accum
            loss.backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += outputs.loss.item()
            count += 1
            pbar.set_postfix(loss=f"{total_loss/count:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss = total_loss / max(count, 1)

        test_acc = evaluate(
            model,
            tokenizer,
            test_questions,
            test_answers,
            personas,
            device,
            prompt_question_pool=train_questions,
            max_random_train_questions=max_random_train_questions,
            seed=seed,
            desc=f"TestEval {epoch}/{epochs}",
            max_length=max_length,
        )

        cur_lr = scheduler.get_last_lr()[0]
        print(
            f"[SFTPro] Epoch {epoch}/{epochs}  "
            f"train_loss={train_loss:.4f}  "
            f"test_acc={test_acc:.4f}  "
            f"lr={cur_lr:.2e}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "test_acc": test_acc,
            "lr": cur_lr,
            "lora_r": lora_r,
            "lora_dropout": lora_dropout,
            "max_random_train_questions": max_random_train_questions,
        })

    if save_ckpt:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[SFTPro] Saving checkpoint -> {ckpt_dir}")
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
    else:
        print("[SFTPro] Skipping checkpoint save.")

    hist_path = RESULTS_DIR / "sftpro_persona_history.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"[SFTPro] Done. History -> {hist_path}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Persona-conditioned SFT Pro with random in-context training questions"
    )
    parser.add_argument("--policy-model", default=DEFAULT_POLICY_MODEL,
                        help="Base model path")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM,
                        help="Gradient accumulation steps")
    parser.add_argument("--batch-size", type=int, default=1)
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
    parser.add_argument("--max-random-train-questions", type=int, default=DEFAULT_MAX_RANDOM_TRAIN_QUESTIONS,
                        help="For each sample, randomly draw n in [0, k] and append n other training questions to the prompt")
    parser.add_argument("--save-ckpt", action="store_true",
                        help="Save final checkpoint to --save-path")
    parser.add_argument("--no-lora", action="store_true",
                        help="Disable LoRA (full fine-tune)")
    parser.add_argument("--cuda", default="0",
                        help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.cuda)

    run_sft_pro(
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
        max_length=args.max_length,
        max_random_train_questions=args.max_random_train_questions,
        save_ckpt=args.save_ckpt,
    )
