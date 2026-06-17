#!/usr/bin/env python3
"""
集中管理所有训练配置、路径和超参数。
其他模块统一从这里 import，不在各文件中硬编码。
"""

from pathlib import Path

# ─────────────────────────────────────────────
# 路径
# ─────────────────────────────────────────────
SRC_DIR    = Path(__file__).parent
DATA_DIR   = SRC_DIR / "data"
RESULTS_DIR = SRC_DIR / "results"

# Checkpoint 子目录
SFT_CKPT_DIR = RESULTS_DIR / "sft_checkpoint"
RL_CKPT_TEMPLATE = "rl_checkpoint_ep{epoch}"   # .format(epoch=N)

# 结果文件
RL_HISTORY_FILE   = RESULTS_DIR / "rl_training_history.json"
PIPELINE_RESULT_FILE = RESULTS_DIR / "pipeline_results.json"
EVAL_RESULT_FILE  = RESULTS_DIR / "eval_results.json"
BASELINE_RESULT_DIR = RESULTS_DIR / "baselines"

# ─────────────────────────────────────────────
# 模型
# ─────────────────────────────────────────────
DEFAULT_TARGET_MODEL = "local-model:Qwen/Qwen2.5-32B-Instruct"
DEFAULT_POLICY_MODEL = "local-model:Qwen/Qwen2.5-7B-Instruct"  # 本地权重路径
CUDA_VISIBLE_DEVICES = "6"   # 多卡用逗号分隔，如 "0,1"

# ─────────────────────────────────────────────
# 数据 / 划分
# ─────────────────────────────────────────────
RANDOM_SEED = 42
CATEGORIES  = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9"]

# ─────────────────────────────────────────────
# SFT 超参数
# ─────────────────────────────────────────────
SFT_LR     = 1e-5
SFT_EPOCHS = 3

# ─────────────────────────────────────────────
# RL 超参数
# ─────────────────────────────────────────────
RL_LR     = 1e-5
RL_EPOCHS = 5

# ─────────────────────────────────────────────
# 优化器 / 梯度
# ─────────────────────────────────────────────
GRAD_CLIP_NORM = 1.0

# ─────────────────────────────────────────────
# Policy Model 生成参数
# ─────────────────────────────────────────────
POLICY_MAX_NEW_TOKENS = 256
POLICY_TEMPERATURE    = 1.0     # >0 以便 REINFORCE 采样多样性

# ─────────────────────────────────────────────
# LoRA 配置
# ─────────────────────────────────────────────
LORA_R           = 16
LORA_ALPHA       = 32
LORA_DROPOUT     = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"]

# ─────────────────────────────────────────────
# 日志
# ─────────────────────────────────────────────
# 进度显示由 tqdm 负责，无需手动设置打印间隔

# ─────────────────────────────────────────────
# 并发
# ─────────────────────────────────────────────
# Target LLM API 调用的最大并发线程数
# - Eval：按用户并发（最多 MAX_WORKERS 个用户同时请求）
# - RL：按组并发（一个用户的多组 prompt 同时请求）
MAX_WORKERS = 8
