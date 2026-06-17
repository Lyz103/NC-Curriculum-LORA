"""
模型名称映射表
- API_NAME_TO_PAPER : llm_config / 脚本里用的 API 名称  →  论文展示名称
- FILE_STEM_TO_PAPER: 结果文件名后缀（get_model_short_name 生成）→ 论文展示名称

用法示例：
    from model_name_map import FILE_STEM_TO_PAPER
    display = FILE_STEM_TO_PAPER.get(stem, stem)  # 找不到时回退为原始名称
"""

# ── API 名称 → 论文名称 ────────────────────────────────────────────────────────
API_NAME_TO_PAPER = {
    # OpenAI

    "gpt-4o-mini":                           "GPT-4o-mini",
    "gpt-4.1-mini":                          "GPT-4.1-mini",
    "gpt-4.1":                               "GPT-4.1",
    "gpt-4.1-nano":                          "GPT-4.1-nano",
    "gpt-5-ca":                              "GPT-5",
    "gpt-5-mini":                            "GPT-5-mini",
    "gpt-5-nano":                            "GPT-5-nano",
    "gpt-5.4-nano":                          "GPT-5.4-nano",
    "gpt-5.4-mini":                          "GPT-5.4-mini",

    # xAI
    "grok-4-fast":                           "Grok-4-Fast",
    # Google
    "gemini-3-flash-preview-nothinking":     "Gemini3-Flash",
    "gemini-2.5-flash-nothinking":           "Gemini2.5-Flash",
    # "local-model:deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "DS-Llama-8B",
    # DeepSeek
    # "deepseek-v3.2":                         "DeepSeek-V3.2",
    # Zhipu
    "glm-5":                               "GLM-5",
    # Moonshot
    "kimi-k2.5":                             "Kimi-K2.5",
    # MiniMax
    # "MiniMax-M2.5":                          "MiniMax-M2.5",
    # Anthropic
    # "claude-haiku-4-5-20251001":             "Claude-Haiku-4.5",
    # Qwen
    "qwen3-max":                             "Qwen3-Max",
    "qwen3-32b":                             "Qwen3-32B",
    "qwen3-235b-a22b":                       "Qwen3-235B",
    # "qwen2.5-7b-instruct":                   "Qwen2.5-7B",
    # "qwen2.5-14b-instruct":                  "Qwen2.5-14B",
    "qwen2.5-32b-instruct":                  "Qwen2.5-32B",
    "qwen2.5-72b-instruct":                  "Qwen2.5-72B",
    # "local-model:mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B",
    # "qwen3.5-plus":                           "Qwen3.5-Plus",
}


# ── 文件名后缀 → 论文名称 (结果 JSON 文件名中的模型标识) ─────────────────────────
FILE_STEM_TO_PAPER = {
    # OpenAI

    "gpt-4o-mini":                           "GPT-4o-mini",
    "gpt-4.1-mini":                          "GPT-4.1-mini",
    "gpt-4.1":                               "GPT-4.1",
    "gpt-4.1-nano":                          "GPT-4.1-nano",
    "gpt-5-ca":                              "GPT-5",
    "gpt-5-mini":                            "GPT-5-mini",
    "gpt-5-nano":                            "GPT-5-nano",
    "gpt-5.4-nano":                          "GPT-5.4-nano",
    "gpt-5.4-mini":                          "GPT-5.4-mini",

    # xAI
    "grok-4-fast":                           "Grok-4-Fast",
    # Google
    "gemini-3-flash-preview-nothinking":     "Gemini3-Flash",
    "gemini-2.5-flash-nothinking":           "Gemini2.5-Flash",
    # "local-model:deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "DS-Llama-8B",
    # DeepSeek
    # "deepseek-v3.2":                         "DeepSeek-V3.2",
    # Zhipu
    "glm-5":                               "GLM-5",
    # Moonshot
    "kimi-k2.5":                             "Kimi-K2.5",
    # MiniMax
    # "MiniMax-M2.5":                          "MiniMax-M2.5",
    # Anthropic
    # "claude-haiku-4-5-20251001":             "Claude-Haiku-4.5",
    # Qwen
    "qwen3-max":                             "Qwen3-Max",
    "qwen3-32b":                             "Qwen3-32B",
    "qwen3-235b-a22b":                       "Qwen3-235B",
    # "qwen2.5-7b-instruct":                   "Qwen2.5-7B",
    # "qwen2.5-14b-instruct":                  "Qwen2.5-14B",
    "qwen2.5-32b-instruct":                  "Qwen2.5-32B",
    "qwen2.5-72b-instruct":                  "Qwen2.5-72B",
    # "local-model:mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B",
    # "qwen3.5-plus":   
}


def get_paper_name(name: str) -> str:
    """先查 API 名，再查文件名后缀，找不到返回原名。"""
    return FILE_STEM_TO_PAPER.get(name, API_NAME_TO_PAPER.get(name, name))


# ── 定价表（来自 cost.txt，USD / 1K tokens）────────────────────────────────────
# 仅覆盖 API_NAME_TO_PAPER 中存在的模型
# (input_per_1k, output_per_1k)
MODEL_PRICING: dict[str, tuple[float, float]] = {
    # OpenAI  (USD / 1K tokens, from cost.txt)
    "gpt-4o-mini":                       (0.00105,  0.00420),
    "gpt-4.1-mini":                      (0.00280,  0.01120),
    "gpt-4.1-nano":                      (0.00070,   0.00280),
    "gpt-4.1":                           (0.01400,  0.05600),
    "gpt-5-ca":                          (0.00500,  0.04000),
    "gpt-5-mini":                        (0.00175,  0.01400),
    "gpt-5-nano":                        (0.00035,  0.00280),
    "gpt-5.4-nano":                      (0.00140,  0.00875),
    "gpt-5.4-mini":                      (0.00525,  0.03150),
    # xAI
    "grok-4-fast":                       (0.00080,  0.00200),
    # Google
    "gemini-3-flash-preview-nothinking": (0.00200,  0.01200),
    "gemini-2.5-flash-nothinking":       (0.00120,  0.01000),
    # Zhipu
    "glm-5":                             (0.00240,  0.01080),
    # Moonshot
    "kimi-k2.5":                         (0.00280,  0.01470),
    # Qwen3  (阿里云官方定价，非思考模式，RMB/百万 tokens → USD/1K tokens，汇率 7.25)
    # 换算公式：RMB_per_M / 7.25 / 1000
    "qwen3-max":                         (0.00175,  0.00700),   # cost.txt 价格
    "qwen3-235b-a22b":                   (0.000276, 0.001103),  # 2元/M input, 8元/M output (非思考)
    "qwen3-32b":                         (0.000276, 0.001103),  # 2元/M input, 8元/M output (非思考)
    # Qwen2.5  (阿里云官方定价，RMB/百万 tokens → USD/1K tokens)
    "qwen2.5-72b-instruct":              (0.000552, 0.001655),  # 4元/M input, 12元/M output
    "qwen2.5-32b-instruct":              (0.000276, 0.000828),  # 2元/M input,  6元/M output
}


def get_model_price(model_name: str) -> tuple[float, float] | None:
    """返回 (input_per_1k, output_per_1k) USD，模型不在定价表时返回 None。"""
    return MODEL_PRICING.get(model_name)
