#!/usr/bin/env python3
"""
LLM 配置模块 - 统一管理不同 LLM 的 API 配置
"""

import os

from openai import OpenAI

# API Provider 配置
API_PROVIDERS = {
    "chatanywhere": {
        "base_url": os.environ.get("CHATANYWHERE_BASE_URL", ""),
        "api_key": os.environ.get("CHATANYWHERE_API_KEY", ""),
    },
    "aliyun": {
        "base_url": os.environ.get("ALIYUN_BASE_URL", ""),
        "api_key": os.environ.get("ALIYUN_API_KEY", ""),
    },
    "kimi": {
        "base_url": os.environ.get("KIMI_BASE_URL", ""),
        "api_key": os.environ.get("KIMI_API_KEY", ""),
    },
    "local": {
        "base_url": os.environ.get("LOCAL_BASE_URL", ""),
        "api_key": os.environ.get("LOCAL_API_KEY", ""),
    },
    "aiapi": {
        "base_url": os.environ.get("AIAPI_BASE_URL", ""),
        "api_key": os.environ.get("AIAPI_API_KEY", "")
    },
}
# baseline_zeroshot_results_gemini-3-flash-preview-nothinking.json
# 模型到 Provider 的映射
MODEL_PROVIDER_MAP = {
    # GPT 系列 -> chatanywhere
    # "gpt-4o": "chatanywhere",
    "local-model:Qwen/Qwen2.5-7B-Instruct": "local",
    "local-model:Qwen/Qwen2.5-14B-Instruct": "local",
    "local-model:Qwen/Qwen2.5-32B-Instruct": "local",
    "local-model:deepseek-ai/DeepSeek-R1-Distill-Qwen-14B": "local",
    "local-model:deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": "local",
    "local-model:deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "local",
    "local-model:mistralai/Mistral-7B-Instruct-v0.3": "local",
    "local-model:mistralai/Mistral-Small-24B-Instruct-2501": "local",

    "gpt-4o-mini": "aiapi",
    "gpt-4.1-mini": "aiapi",
    "grok-4-fast": "chatanywhere",
    "grok-4-1-fast-non-reasoning": "aiapi",
    "gemini-3-flash-preview": "aiapi",
    "gemini-2.5-flash": "aiapi",
    "gemini-2.5-flash-nothinking": "chatanywhere",
    "gpt-3.5-turbo": "chatanywhere",
    "gpt-5-ca": "chatanywhere",
    "gpt-4.1": "chatanywhere",
    "gpt-5-mini": "chatanywhere",
    "deepseek-v3.2": "chatanywhere",
    "glm-4.7": "aliyun",
    "kimi-k2.5": "kimi",
    "MiniMax-M2.5": "aliyun",
    "claude-haiku-4-5-20251001": "chatanywhere",
    # Qwen 系列 -> aliyun
    "qwen3-max": "aliyun",
    "qwen3-32b": "aliyun",
    "qwen3-235b-a22b": "chatanywhere",
    "qwen2.5-7b-instruct": "aliyun",
    "qwen2.5-14b-instruct": "aliyun",
    "qwen2.5-32b-instruct": "aliyun",
    "qwen2.5-72b-instruct": "aliyun",
    "qwen3-8b": "aliyun",
    "qwen3-14b": "aliyun",
    "qwen2.5-72b-instruct": "aliyun",
    "qwen3.5-plus": "aliyun",
      "gpt-4.1": "aiapi",
  "gpt-5-ca": "chatanywhere",
  "gpt-5.4-mini": "aiapi",
  "gpt-5.4-nano": "chatanywhere",
  "gpt-5-nano": "chatanywhere",
  "kimi-k2.5": "chatanywhere",
  "glm-5": "chatanywhere",
    "gpt-4.1-nano": "aiapi",
    "gpt-5.4-nano": "chatanywhere",
    "gpt-5-mini": "aiapi",
    "gpt-5": "aiapi",

}

# Embedding 模型配置
EMBEDDING_MODELS = {
    "text-embedding-3-small": "chatanywhere",
    "text-embedding-3-large": "chatanywhere",
    "text-embedding-ada-002": "chatanywhere",
    "text-embedding-v3": "aliyun",
}

# 默认模型
DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

# 模型特殊请求体参数（extra_body）
MODEL_EXTRA_BODY = {
    "kimi-k2.5": {"thinking": {"type": "disabled"}},
    "qwen3-235b-a22b": {"enable_thinking": False},
    "qwen3-32b": {"enable_thinking": False},
    "qwen3-8b": {"enable_thinking": False},
    "qwen3-14b": {"enable_thinking": False},
    "qwen3.5-plus": {"enable_thinking": False},
}
MODEL_REASONING_EFFORT = {
    "gpt-5-ca": "minimal",
    "gemini-3-flash-preview": "minimal",
    "gemini-2.5-flash": "none",
    "gpt-5-mini": "minimal",
    "gpt-5-nano": "minimal",
    "gpt-5.4-nano": "minimal",
    "gpt-5.4-mini": "minimal",
}

def get_provider_for_model(model_name: str) -> str:
    """根据模型名称获取对应的 provider"""
    # 精确匹配
    if model_name in MODEL_PROVIDER_MAP:
        print(MODEL_PROVIDER_MAP)
        print(f"Model '{model_name}' mapped to provider '{MODEL_PROVIDER_MAP[model_name]}'")
        return MODEL_PROVIDER_MAP[model_name]

    # 前缀匹配
    model_lower = model_name.lower()
    if model_lower.startswith("gpt"):
        return "chatanywhere"
    elif model_lower.startswith("qwen"):
        return "aliyun"

    # 默认使用 chatanywhere
    print(f"Warning: Unknown model '{model_name}', defaulting to chatanywhere")
    return "chatanywhere"


def get_client(model_name: str) -> OpenAI:
    """根据模型名称获取对应的 OpenAI 客户端"""
    provider = get_provider_for_model(model_name)
    config = API_PROVIDERS[provider]
    return OpenAI(api_key=config["api_key"], base_url=config["base_url"])


def get_extra_body(model_name: str) -> dict:
    """返回模型特定的 extra_body 参数（如关闭 thinking）"""
    return MODEL_EXTRA_BODY.get(model_name, {})

def get_reasoning_effort(model_name: str):
    """根据模型名称返回推理努力程度（thinking 参数）"""
    return MODEL_REASONING_EFFORT.get(model_name, None)

def get_embedding_client(embedding_model: str) -> OpenAI:
    """根据 embedding 模型名称获取对应的 OpenAI 客户端"""
    provider = EMBEDDING_MODELS.get(embedding_model, "chatanywhere")
    config = API_PROVIDERS[provider]
    return OpenAI(api_key=config["api_key"], base_url=config["base_url"])


def get_model_short_name(model_name: str) -> str:
    """获取模型的简短名称，用于文件命名"""
    # 移除常见后缀和前缀，生成简短名称
    short_name = model_name.replace("-instruct", "").replace("-turbo", "")
    short_name = short_name.replace(".", "_")
    return short_name


def get_output_filename(base_name: str, model_name: str, extension: str = ".json") -> str:
    """生成包含模型名称的输出文件名

    Args:
        base_name: 基础文件名，如 "baseline_zeroshot_results"
        model_name: 模型名称
        extension: 文件扩展名

    Returns:
        包含模型名称的文件名，如 "baseline_zeroshot_results_gpt-4o-mini.json"
    """
    model_short = get_model_short_name(model_name)
    if base_name.endswith(extension):
        base_name = base_name[:-len(extension)]
    return f"{base_name}_{model_short}{extension}"


# 可用模型列表（用于命令行帮助）
AVAILABLE_MODELS = list(MODEL_PROVIDER_MAP.keys())
