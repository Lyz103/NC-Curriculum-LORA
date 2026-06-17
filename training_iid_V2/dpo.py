#!/usr/bin/env python3
"""
Persona-conditioned DPO：用 persona + 问题 的偏好对微调 LLM 预测问卷答案。

和 sft.py 使用同一份数据：
  训练集：train_questions.json
  测试集：test_questions.json

DPO 偏好对构造：
  chosen   = 真实答案
  rejected = 同题其它错误选项

用法：
  python dpo.py --policy-model <sft_ckpt_or_base> [--ref-model <sft_ckpt_or_base>] ...
"""

import argparse
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import AutoPeftModelForCausalLM, LoraConfig, TaskType, get_peft_model
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False
    AutoPeftModelForCausalLM = None
    print("[DPO] peft not found — LoRA / adapter checkpoint loading unavailable.")

# ── Paths ──────────────────────────────────────────────────────────────────────
SRC_DIR = Path(__file__).parent
DATA_DIR = SRC_DIR / "data"

TRAIN_Q_FILE = DATA_DIR / "train_questions.json"
TEST_Q_FILE = DATA_DIR / "test_questions.json"
ANSWERS_FILE = DATA_DIR / "answers.json"
PERSONAS_FILE = DATA_DIR / "personas.json"

RESULTS_DIR = SRC_DIR / "results"
DEFAULT_CKPT_DIR = RESULTS_DIR / "dpo_persona_checkpoint"

# ── Defaults ───────────────────────────────────────────────────────────────────
DEFAULT_POLICY_MODEL = "local-model:Qwen/Qwen2.5-7B-Instruct"
DEFAULT_LR = 5e-6
DEFAULT_EPOCHS = 3
DEFAULT_GRAD_ACCUM = 4
DEFAULT_BETA = 0.1
DEFAULT_SEED = 42
DEFAULT_MAX_REJECTED = 0
DEFAULT_EVAL_EVERY_SAMPLES = 500
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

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
    user_content = (
        f"[居民档案]\n{persona}\n\n"
        f"[问题] {question['question_text']}\n"
        f"选项：\n{format_options(question['question_options'])}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


OPTION_ID_RE = re.compile(r"^\s*(-?\d+)")


def extract_option_ids(options: List[str]) -> List[int]:
    option_ids: List[int] = []
    for idx, opt in enumerate(options):
        match = OPTION_ID_RE.match(opt)
        option_ids.append(int(match.group(1)) if match else idx)
    return option_ids


# ── Dataset ────────────────────────────────────────────────────────────────────


class PersonaDPODataset(Dataset):
    """每条样本 = (messages, chosen_answer, rejected_answer)。"""

    def __init__(
        self,
        questions: List[dict],
        answers: Dict[int, Dict[str, int]],
        personas: Dict[int, str],
        max_rejected_per_sample: int = DEFAULT_MAX_REJECTED,
        seed: int = DEFAULT_SEED,
    ):
        rng = random.Random(seed)
        self.samples = []

        for uid, persona in personas.items():
            user_answers = answers.get(uid, {})
            for q in questions:
                qid = q["question_id"]
                if qid not in user_answers:
                    continue

                gold = user_answers[qid]
                option_ids = extract_option_ids(q["question_options"])
                rejected_ids = [opt_id for opt_id in option_ids if opt_id != gold]
                if not rejected_ids:
                    continue

                if max_rejected_per_sample > 0 and len(rejected_ids) > max_rejected_per_sample:
                    rejected_ids = rng.sample(rejected_ids, max_rejected_per_sample)

                messages = build_messages(persona, q)
                for rejected in rejected_ids:
                    self.samples.append(
                        {
                            "uid": uid,
                            "qid": qid,
                            "messages": messages,
                            "chosen": str(gold),
                            "rejected": str(rejected),
                        }
                    )

        rng.shuffle(self.samples)
        print(
            f"[DPO] preference pairs={len(self.samples)}  "
            f"max_rejected_per_sample={max_rejected_per_sample or 'all'}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def _encode_chat_completion(
    messages: List[dict],
    answer_str: str,
    tokenizer,
    max_length: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = prompt_text + answer_str + tokenizer.eos_token

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    loss_mask = [0] * len(prompt_ids) + [1] * max(0, len(full_ids) - len(prompt_ids))

    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        loss_mask = loss_mask[:max_length]

    return torch.tensor(full_ids, dtype=torch.long), torch.tensor(loss_mask, dtype=torch.long)


def _pad_tensor_list(tensors: List[torch.Tensor], pad_value: int) -> torch.Tensor:
    max_len = max(t.size(0) for t in tensors)
    out = torch.full((len(tensors), max_len), pad_value, dtype=tensors[0].dtype)
    for i, tensor in enumerate(tensors):
        out[i, : tensor.size(0)] = tensor
    return out


def collate_fn(batch, tokenizer, max_length: int):
    chosen_ids = []
    chosen_loss_masks = []
    rejected_ids = []
    rejected_loss_masks = []
    chosen_attention_masks = []
    rejected_attention_masks = []

    for item in batch:
        c_ids, c_mask = _encode_chat_completion(
            item["messages"], item["chosen"], tokenizer, max_length
        )
        r_ids, r_mask = _encode_chat_completion(
            item["messages"], item["rejected"], tokenizer, max_length
        )
        chosen_ids.append(c_ids)
        chosen_loss_masks.append(c_mask)
        rejected_ids.append(r_ids)
        rejected_loss_masks.append(r_mask)
        chosen_attention_masks.append(torch.ones_like(c_ids))
        rejected_attention_masks.append(torch.ones_like(r_ids))

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    chosen_input_ids = _pad_tensor_list(chosen_ids, pad_id)
    chosen_loss_mask = _pad_tensor_list(chosen_loss_masks, 0)
    chosen_attention_mask = _pad_tensor_list(chosen_attention_masks, 0)
    rejected_input_ids = _pad_tensor_list(rejected_ids, pad_id)
    rejected_loss_mask = _pad_tensor_list(rejected_loss_masks, 0)
    rejected_attention_mask = _pad_tensor_list(rejected_attention_masks, 0)

    return {
        "chosen_input_ids": chosen_input_ids,
        "chosen_attention_mask": chosen_attention_mask,
        "chosen_loss_mask": chosen_loss_mask,
        "rejected_input_ids": rejected_input_ids,
        "rejected_attention_mask": rejected_attention_mask,
        "rejected_loss_mask": rejected_loss_mask,
    }


# ── Model loading ──────────────────────────────────────────────────────────────


def is_peft_checkpoint(model_path: str) -> bool:
    path = Path(model_path)
    return path.is_dir() and (path / "adapter_config.json").exists()


def load_model_and_tokenizer(
    model_path: str,
    trainable: bool,
    use_lora: bool = True,
    lora_r: int = LORA_R,
    lora_dropout: float = LORA_DROPOUT,
):
    print(f"[DPO] Loading model: {model_path}  trainable={trainable}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if is_peft_checkpoint(model_path):
        if not HAS_PEFT:
            raise ImportError("[DPO] peft is required to load adapter checkpoints.")
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            is_trainable=trainable,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        if trainable and use_lora and HAS_PEFT:
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=LORA_ALPHA,
                lora_dropout=lora_dropout,
                target_modules=LORA_TARGET_MODULES,
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)

    if trainable:
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()
        else:
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"[DPO] Trainable params: {n_params:,}")
    else:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

    return model, tokenizer


# ── Helpers ────────────────────────────────────────────────────────────────────


def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


def batch_sequence_logps(model, input_ids, attention_mask, loss_mask) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits.float()
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_loss_mask = loss_mask[:, 1:].float()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logps * shift_loss_mask).sum(dim=-1)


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

            pred_int = None
            for token in pred_str.split():
                if token.isdigit():
                    pred_int = int(token)
                    break

            if pred_int is not None and pred_int == user_answers[qid]:
                correct += 1
            total += 1
            pbar.set_postfix(acc=f"{correct / total:.3f}" if total else "N/A")
    return correct / total if total else 0.0


# ── Training ───────────────────────────────────────────────────────────────────


def run_dpo(
    policy_model_path: str = DEFAULT_POLICY_MODEL,
    ref_model_path: str = None,
    lr: float = DEFAULT_LR,
    epochs: int = DEFAULT_EPOCHS,
    beta: float = DEFAULT_BETA,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    seed: int = DEFAULT_SEED,
    save_path: str = None,
    warmup_ratio: float = 0.1,
    use_lora: bool = True,
    lora_r: int = LORA_R,
    lora_dropout: float = LORA_DROPOUT,
    batch_size: int = 1,
    max_length: int = 4096,
    max_rejected_per_sample: int = DEFAULT_MAX_REJECTED,
    eval_every_samples: int = DEFAULT_EVAL_EVERY_SAMPLES,
):
    random.seed(seed)
    torch.manual_seed(seed)
    ref_model_path = ref_model_path or policy_model_path

    print("[DPO] Loading data ...")
    train_questions = load_questions(TRAIN_Q_FILE)
    test_questions = load_questions(TEST_Q_FILE)
    answers = load_answers()
    personas = load_personas()
    valid_uids = set(answers.keys()) & set(personas.keys())
    answers = {uid: answers[uid] for uid in valid_uids}
    personas = {uid: personas[uid] for uid in valid_uids}

    test_answers = filter_answers_by_questions(answers, test_questions)
    print(f"[DPO] Test answer entries: {sum(len(v) for v in test_answers.values())}")

    print(f"[DPO] Users: {len(personas)}  Train Qs: {len(train_questions)}  Test Qs: {len(test_questions)}")

    policy_model, tokenizer = load_model_and_tokenizer(
        policy_model_path,
        trainable=True,
        use_lora=use_lora,
        lora_r=lora_r,
        lora_dropout=lora_dropout,
    )
    ref_model, _ = load_model_and_tokenizer(
        ref_model_path,
        trainable=False,
        use_lora=False,
    )

    device = next(policy_model.parameters()).device

    train_dataset = PersonaDPODataset(
        train_questions,
        answers,
        personas,
        max_rejected_per_sample=max_rejected_per_sample,
        seed=seed,
    )
    if len(train_dataset) == 0:
        raise ValueError("[DPO] No preference pairs were constructed.")

    make_batch = lambda batch: collate_fn(batch, tokenizer, max_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_batch,
    )

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    scheduler = cosine_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"[DPO] total_steps={total_steps}  warmup_steps={warmup_steps}  grad_accum={grad_accum}")

    ckpt_dir = Path(save_path) if save_path else DEFAULT_CKPT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history = []
    global_seen_samples = 0
    next_eval_at = eval_every_samples if eval_every_samples > 0 else None
    last_eval_seen_samples = -1
    last_test_acc = None
    for epoch in range(1, epochs + 1):
        policy_model.train()
        total_loss = 0.0
        total_reward_margin = 0.0
        total_pair_acc = 0.0
        count = 0
        optimizer.zero_grad()
        epoch_eval_events = []

        pbar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"DPO Epoch {epoch}/{epochs}",
            dynamic_ncols=True,
        )
        for step, batch in pbar:
            chosen_input_ids = batch["chosen_input_ids"].to(device)
            chosen_attention_mask = batch["chosen_attention_mask"].to(device)
            chosen_loss_mask = batch["chosen_loss_mask"].to(device)
            rejected_input_ids = batch["rejected_input_ids"].to(device)
            rejected_attention_mask = batch["rejected_attention_mask"].to(device)
            rejected_loss_mask = batch["rejected_loss_mask"].to(device)

            policy_chosen = batch_sequence_logps(
                policy_model, chosen_input_ids, chosen_attention_mask, chosen_loss_mask
            )
            policy_rejected = batch_sequence_logps(
                policy_model, rejected_input_ids, rejected_attention_mask, rejected_loss_mask
            )

            with torch.no_grad():
                ref_chosen = batch_sequence_logps(
                    ref_model, chosen_input_ids, chosen_attention_mask, chosen_loss_mask
                )
                ref_rejected = batch_sequence_logps(
                    ref_model, rejected_input_ids, rejected_attention_mask, rejected_loss_mask
                )

            reward_margin = (policy_chosen - policy_rejected) - (ref_chosen - ref_rejected)
            logits = beta * reward_margin
            batch_loss = -F.logsigmoid(logits)
            loss = batch_loss.mean()
            (loss / grad_accum).backward()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    1.0,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += float(loss.detach().item())
            total_reward_margin += float(reward_margin.mean().detach().item())
            total_pair_acc += float((reward_margin > 0).float().mean().detach().item())
            count += 1
            global_seen_samples += chosen_input_ids.size(0)
            pbar.set_postfix(
                loss=f"{total_loss / count:.4f}",
                pair_acc=f"{total_pair_acc / count:.3f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

            while next_eval_at is not None and global_seen_samples >= next_eval_at:
                test_acc = evaluate(
                    policy_model,
                    tokenizer,
                    test_questions,
                    test_answers,
                    personas,
                    device,
                    desc=f"TestEval seen={next_eval_at}",
                    max_length=max_length,
                )
                cur_lr = scheduler.get_last_lr()[0]
                event = {
                    "epoch": epoch,
                    "step": step + 1,
                    "seen_samples": next_eval_at,
                    "train_loss": total_loss / max(count, 1),
                    "train_pair_acc": total_pair_acc / max(count, 1),
                    "train_reward_margin": total_reward_margin / max(count, 1),
                    "test_acc": test_acc,
                    "lr": cur_lr,
                }
                epoch_eval_events.append(event)
                last_eval_seen_samples = next_eval_at
                last_test_acc = test_acc
                print(
                    f"[DPO] InterimEval epoch={epoch} step={step + 1} "
                    f"seen_samples={next_eval_at} "
                    f"train_loss={event['train_loss']:.4f} "
                    f"train_pair_acc={event['train_pair_acc']:.4f} "
                    f"test_acc={test_acc:.4f} "
                    f"lr={cur_lr:.2e}"
                )
                policy_model.train()
                next_eval_at += eval_every_samples

        train_loss = total_loss / max(count, 1)
        train_pair_acc = total_pair_acc / max(count, 1)
        train_reward_margin = total_reward_margin / max(count, 1)

        if last_eval_seen_samples == global_seen_samples and last_test_acc is not None:
            test_acc = last_test_acc
        else:
            test_acc = evaluate(
                policy_model,
                tokenizer,
                test_questions,
                test_answers,
                personas,
                device,
                desc=f"TestEval {epoch}/{epochs}",
                max_length=max_length,
            )
            last_eval_seen_samples = global_seen_samples
            last_test_acc = test_acc

        cur_lr = scheduler.get_last_lr()[0]
        print(
            f"[DPO] Epoch {epoch}/{epochs}  "
            f"train_loss={train_loss:.4f}  "
            f"train_pair_acc={train_pair_acc:.4f}  "
            f"train_reward_margin={train_reward_margin:.4f}  "
            f"test_acc={test_acc:.4f}  "
            f"lr={cur_lr:.2e}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_pair_acc": train_pair_acc,
                "train_reward_margin": train_reward_margin,
                "test_acc": test_acc,
                "lr": cur_lr,
                "beta": beta,
                "lora_r": lora_r,
                "lora_dropout": lora_dropout,
                "seen_samples": global_seen_samples,
                "eval_every_samples": eval_every_samples,
                "intermediate_evals": epoch_eval_events,
            }
        )

    print(f"[DPO] Saving checkpoint -> {ckpt_dir}")
    policy_model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))

    hist_path = RESULTS_DIR / "dpo_persona_history.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"[DPO] Done. History -> {hist_path}")
    return history


# ── CLI ────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Persona-conditioned DPO for survey answer prediction")
    parser.add_argument("--policy-model", default=DEFAULT_POLICY_MODEL,
                        help="Policy model path: base model or SFT/DPO checkpoint")
    parser.add_argument("--ref-model", default=None,
                        help="Reference model path; defaults to --policy-model")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM,
                        help="Gradient accumulation steps")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=2048,
                        help="Max tokenized sequence length")
    parser.add_argument("--max-rejected-per-sample", type=int, default=DEFAULT_MAX_REJECTED,
                        help="每条样本最多采样多少个 rejected；0 表示使用全部错误选项")
    parser.add_argument("--eval-every-samples", type=int, default=DEFAULT_EVAL_EVERY_SAMPLES,
                        help="每处理多少个训练样本做一次测试；0 表示只在每个 epoch 结束时测试")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--save-path", default=None,
                        help="Checkpoint output directory")
    parser.add_argument("--lora-r", type=int, default=LORA_R,
                        help="LoRA rank")
    parser.add_argument("--lora-dropout", type=float, default=LORA_DROPOUT,
                        help="LoRA dropout")
    parser.add_argument("--no-lora", action="store_true",
                        help="Disable LoRA when --policy-model is a base model")
    parser.add_argument("--cuda", default="0",
                        help="CUDA_VISIBLE_DEVICES")
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.cuda)

    run_dpo(
        policy_model_path=args.policy_model,
        ref_model_path=args.ref_model,
        lr=args.lr,
        epochs=args.epochs,
        beta=args.beta,
        grad_accum=args.grad_accum,
        seed=args.seed,
        save_path=args.save_path,
        warmup_ratio=args.warmup_ratio,
        use_lora=not args.no_lora,
        lora_r=args.lora_r,
        lora_dropout=args.lora_dropout,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_rejected_per_sample=args.max_rejected_per_sample,
        eval_every_samples=args.eval_every_samples,
    )
