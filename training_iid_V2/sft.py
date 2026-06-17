#!/usr/bin/env python3
"""
Persona-conditioned SFT：用 persona + 问题 微调 LLM 预测问卷答案。

训练集：train_questions.json   （10 道题 × 所有用户）
测试集：test_questions.json（40 道题 × 所有用户）

输入格式（chat）：
  system: 角色说明
  user:   [居民档案] <life_history>\n\n[问题] <question_text>\n<options>
  assistant: <answer_int>   （如 "2"）

用法：
  python sft.py [--policy-model <path>] [--epochs 3] [--lr 1e-5] ...
"""

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import LoraConfig, TaskType, get_peft_model
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    print("[SFT] peft not found — training full model weights (no LoRA).")

# ── Paths ──────────────────────────────────────────────────────────────────────
SRC_DIR   = Path(__file__).parent
DATA_DIR  = SRC_DIR / "data"

TRAIN_Q_FILE = DATA_DIR / "train_questions.json"
TEST_Q_FILE  = DATA_DIR / "test_questions.json"
ANSWERS_FILE = DATA_DIR / "answers.json"
PERSONAS_FILE = DATA_DIR / "personas.json"

RESULTS_DIR = SRC_DIR / "results"
DEFAULT_CKPT_DIR = RESULTS_DIR / "sft_persona_checkpoint"

# ── Defaults ───────────────────────────────────────────────────────────────────
DEFAULT_POLICY_MODEL = "local-model:Qwen/Qwen2.5-7B-Instruct"
DEFAULT_LR     = 1e-5
DEFAULT_EPOCHS = 3
DEFAULT_GRAD_ACCUM = 4
DEFAULT_SEED   = 42
LORA_R         = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]

# ── Data loading ───────────────────────────────────────────────────────────────

def load_questions(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_answers() -> Dict[int, Dict[str, int]]:
    with open(ANSWERS_FILE, encoding="utf-8") as f:
        raw = json.load(f)
    answers: Dict[int, Dict[str, int]] = {}
    for item in raw:
        uid = item["user_id"]
        qid = item["question_id"]
        ans = item["answer"]
        answers.setdefault(uid, {})[qid] = ans
    return answers


def load_personas() -> Dict[int, str]:
    with open(PERSONAS_FILE, encoding="utf-8") as f:
        raw = json.load(f)
    return {item["user_id"]: item["life_history"] for item in raw}


def filter_answers_by_questions(
    answers: Dict[int, Dict[str, int]],
    questions: List[dict],
) -> Dict[int, Dict[str, int]]:
    question_ids = {question["question_id"] for question in questions}
    filtered_answers: Dict[int, Dict[str, int]] = {}
    for uid, user_answers in answers.items():
        matched_answers = {
            qid: answer for qid, answer in user_answers.items() if qid in question_ids
        }
        if matched_answers:
            filtered_answers[uid] = matched_answers
    return filtered_answers


# ── Prompt construction ────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "你是一个社区居民问卷模拟系统。"
    "根据给定居民的个人档案（生命历史），预测该居民对社区调查问题的回答。"
    "只输出选项编号（如 0、1、2……），不要输出任何其他文字。"
)


def format_options(options: List[str]) -> str:
    return "\n".join(f"  {opt}" for opt in options)


def build_messages(persona: str, question: dict) -> List[dict]:
    """构造 chat messages（不含 assistant 回复）。"""
    user_content = (
        f"[居民档案]\n{persona}\n\n"
        f"[问题] {question['question_text']}\n"
        f"选项：\n{format_options(question['question_options'])}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]


# ── Dataset ────────────────────────────────────────────────────────────────────

class PersonaQADataset(Dataset):
    """每条样本 = (messages, answer_str)。"""

    def __init__(
        self,
        questions: List[dict],
        answers: Dict[int, Dict[str, int]],
        personas: Dict[int, str],
        tokenizer,
        max_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.samples = []
        for uid, persona in personas.items():
            user_answers = answers.get(uid, {})
            for q in questions:
                qid = q["question_id"]
                if qid not in user_answers:
                    continue
                messages = build_messages(persona, q)
                answer_str = str(user_answers[qid])
                self.samples.append((messages, answer_str))

        print(f"[Dataset] samples={len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        messages, answer_str = self.samples[idx]
        return messages, answer_str


def collate_fn(batch, tokenizer, max_length: int):
    """
    把 messages + answer 拼成完整对话，
    只在 assistant 回复 token 上计算 loss（causal LM）。
    """
    input_ids_list = []
    labels_list = []

    for messages, answer_str in batch:
        # Tokenize the prompt (without answer)
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        # Tokenize the full sequence (prompt + answer + eos)
        full_text = prompt_text + answer_str + tokenizer.eos_token

        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids   = tokenizer.encode(full_text,   add_special_tokens=False)

        if len(full_ids) > max_length:
            answer_ids = full_ids[len(prompt_ids):]   # answer token + eos，通常 2 个 token
            max_prompt_len = max_length - len(answer_ids)
            if max_prompt_len > 0:
                prompt_ids = prompt_ids[:max_prompt_len]
                full_ids   = prompt_ids + answer_ids
            # else: 极罕见（answer 本身超长），回退到头部截断，此时 loss=0 可接受

        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]

        # Pad to same length within batch done by DataLoader collate; here just return tensors
        input_ids_list.append(torch.tensor(full_ids,  dtype=torch.long))
        labels_list.append(torch.tensor(labels,       dtype=torch.long))

    # Pad to max length in batch
    max_len = max(t.size(0) for t in input_ids_list)
    pad_id  = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    input_ids_padded = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels_padded    = torch.full((len(batch), max_len), -100,   dtype=torch.long)
    attn_mask        = torch.zeros(len(batch), max_len, dtype=torch.long)

    for i, (ids, lbs) in enumerate(zip(input_ids_list, labels_list)):
        n = ids.size(0)
        input_ids_padded[i, :n] = ids
        labels_padded[i, :n]    = lbs
        attn_mask[i, :n]        = 1

    return {
        "input_ids":      input_ids_padded,
        "attention_mask": attn_mask,
        "labels":         labels_padded,
    }


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model_and_tokenizer(
    model_path: str,
    use_lora: bool = True,
    lora_r: int = LORA_R,
    lora_dropout: float = LORA_DROPOUT,
):
    print(f"[SFT] Loading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    if use_lora and HAS_PEFT:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=lora_dropout,
            target_modules=LORA_TARGET_MODULES,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
    else:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[SFT] Trainable params: {n_params:,}")

    return model, tokenizer


# ── LR scheduler ──────────────────────────────────────────────────────────────

def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


# ── Evaluation ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    questions: List[dict],
    answers: Dict[int, Dict[str, int]],
    personas: Dict[int, str],
    device,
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
            messages = build_messages(persona, q)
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
            # Extract first token that looks like a number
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


# ── Training ───────────────────────────────────────────────────────────────────

def run_sft(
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
):
    random.seed(seed)
    torch.manual_seed(seed)

    # ── Load data ──
    print("[SFT] Loading data ...")
    train_questions = load_questions(TRAIN_Q_FILE)
    test_questions  = load_questions(TEST_Q_FILE)
    answers  = load_answers()
    personas = load_personas()
    valid_uids = set(answers.keys()) & set(personas.keys())
    answers  = {uid: answers[uid]  for uid in valid_uids}
    personas = {uid: personas[uid] for uid in valid_uids}

    test_answers = filter_answers_by_questions(answers, test_questions)
    print(f"[SFT] Test answer entries: {sum(len(v) for v in test_answers.values())}")

    print(f"[SFT] Users: {len(personas)}  Train Qs: {len(train_questions)}  Test Qs: {len(test_questions)}")

    # ── Load model ──
    model, tokenizer = load_model_and_tokenizer(
        model_path, use_lora=use_lora, lora_r=lora_r, lora_dropout=lora_dropout
    )

    # Determine device for eval (model may be on multiple GPUs)
    device = next(model.parameters()).device

    # ── Build dataset ──
    train_dataset = PersonaQADataset(
        train_questions, answers, personas, tokenizer, max_length,
    )
    print(f"[SFT] Train samples: {len(train_dataset)}")

    make_batch = lambda batch: collate_fn(batch, tokenizer, max_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_batch,
    )

    # ── Optimizer & scheduler ──
    optimizer = AdamW(model.parameters(), lr=lr)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = cosine_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"[SFT] total_steps={total_steps}  warmup_steps={warmup_steps}  grad_accum={grad_accum}")

    ckpt_dir = Path(save_path) if save_path else DEFAULT_CKPT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Training loop ──
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        count = 0
        optimizer.zero_grad()

        pbar = tqdm(enumerate(train_loader), total=len(train_loader),
                    desc=f"Epoch {epoch}/{epochs}", dynamic_ncols=True)
        for step, batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            labels    = batch["labels"].to(device)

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

        # ── Eval on test questions ──
        test_acc = evaluate(
            model, tokenizer, test_questions, test_answers, personas, device,
            desc=f"TestEval {epoch}/{epochs}", max_length=max_length,
        )

        cur_lr = scheduler.get_last_lr()[0]
        print(
            f"[SFT] Epoch {epoch}/{epochs}  "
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
        })

    # ── Save final checkpoint ──
    print(f"[SFT] Saving checkpoint → {ckpt_dir}")
    if use_lora and HAS_PEFT:
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
    else:
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))

    hist_path = RESULTS_DIR / "sft_persona_history.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"[SFT] Done. History → {hist_path}")
    return history


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Persona-conditioned SFT for survey answer prediction")
    parser.add_argument("--policy-model",  default=DEFAULT_POLICY_MODEL,
                        help="Base model path")
    parser.add_argument("--lr",            type=float, default=DEFAULT_LR)
    parser.add_argument("--epochs",        type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--grad-accum",    type=int,   default=DEFAULT_GRAD_ACCUM,
                        help="Gradient accumulation steps")
    parser.add_argument("--batch-size",    type=int,   default=1)
    parser.add_argument("--max-length",    type=int,   default=2048,
                        help="Max tokenized sequence length")
    parser.add_argument("--warmup-ratio",  type=float, default=0.1)
    parser.add_argument("--seed",          type=int,   default=DEFAULT_SEED)
    parser.add_argument("--save-path",     default=None,
                        help="Checkpoint output directory")
    parser.add_argument("--lora-r",        type=int,   default=LORA_R,
                        help="LoRA rank")
    parser.add_argument("--lora-dropout",  type=float, default=LORA_DROPOUT,
                        help="LoRA dropout")
    parser.add_argument("--no-lora",       action="store_true",
                        help="Disable LoRA (full fine-tune)")
    parser.add_argument("--cuda",          default="0",
                        help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.cuda)

    run_sft(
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
    )
