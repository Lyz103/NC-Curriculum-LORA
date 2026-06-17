#!/usr/bin/env python3
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List


THIS_DIR = Path(__file__).resolve().parent
DATA_PATH = THIS_DIR / "data" / "personas.json"
DEFAULT_OUTPUT_PATH = THIS_DIR / "data" / "persona_parts.json"
DEFAULT_CHECKPOINT_PATH = THIS_DIR / "data" / "persona_parts.partial.json"
MODEL_NAME = "gpt-4.1"


SYSTEM_PROMPT = """你是一个社会调查文本结构化助手。

你的任务是把每份中文生命史文本稳定地划分为四个部分，必须严格使用下面四类：
1. basic_information_and_growth
2. education_work_and_migration
3. marriage_family_and_care
4. community_interaction_and_values

要求：
- 必须覆盖原文中的关键信息，但不要编造。
- 允许某一部分为空字符串，但只有在原文确实没有相关内容时才允许。
- 如果原文是多段叙述，优先按语义段落归并，而不是按字数硬切。
- 如果某个句子同时涉及两类内容，放到信息重心更强的那一类。
- 保留原文语言风格，尽量抽取原句或轻微整理，不要改写成总结评论。
- 输出必须是一个 JSON 对象，且只能包含这四个键。
"""


USER_PROMPT_TEMPLATE = """请把下面这份生命史划分为四部分。

划分标准：
- basic_information_and_growth：出生、籍贯、民族、父母和原生家庭、童年、成长环境
- education_work_and_migration：求学、辍学、大学、工作、创业、退休、搬迁/迁居
- marriage_family_and_care：婚姻、配偶、子女、老人照护、家庭责任、家庭经济压力
- community_interaction_and_values：社区参与、邻里关系、物业评价、公共事务态度、生活重心、价值观

原始生命史：
{life_history}

只输出 JSON。"""


def _load_llm_config_module():
    candidates = [
        THIS_DIR / "llm_config.py",
        THIS_DIR.parent / "small_EXP_person_num" / "llm_config.py",
    ]
    for path in candidates:
        if not path.exists():
            continue
        spec = importlib.util.spec_from_file_location("latent_profile_llm_config", path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    raise RuntimeError("Could not find a usable llm_config.py for OpenAI client setup.")


def get_client():
    llm_config = _load_llm_config_module()
    return llm_config.get_client(MODEL_NAME)


def extract_response_text(response) -> str:
    if hasattr(response, "choices") and response.choices:
        message = response.choices[0].message
        if hasattr(message, "content"):
            return message.content
    raise RuntimeError("Unsupported response format from model client.")


def parse_json_content(content: str) -> Dict[str, str]:
    content = content.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Model output does not contain a JSON object.")
    obj = json.loads(content[start:end + 1])
    required = [
        "basic_information_and_growth",
        "education_work_and_migration",
        "marriage_family_and_care",
        "community_interaction_and_values",
    ]
    missing = [key for key in required if key not in obj]
    if missing:
        raise ValueError(f"Missing keys in model output: {missing}")
    return {key: (obj.get(key, "") or "").strip() for key in required}


def split_one(client, life_history: str, max_retries: int = 5) -> Dict[str, str]:
    user_prompt = USER_PROMPT_TEMPLATE.format(life_history=life_history)
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                temperature=0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = extract_response_text(response)
            return parse_json_content(content)
        except Exception as exc:
            if attempt == max_retries:
                raise
            wait_s = min(20, 2 * attempt)
            print(f"[retry {attempt}/{max_retries}] split failed: {exc}; sleeping {wait_s}s", file=sys.stderr)
            time.sleep(wait_s)
    raise RuntimeError("Unreachable retry loop exit.")


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Split life histories into four parts using gpt-4.1")
    parser.add_argument("--input", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N entries for smoke testing")
    args = parser.parse_args()

    items: List[Dict[str, str]] = load_json(args.input)
    if args.limit is not None:
        items = items[: args.limit]

    checkpoint = {}
    if args.checkpoint.exists():
        checkpoint = load_json(args.checkpoint)
        print(f"Loaded checkpoint with {len(checkpoint)} processed entries")

    client = get_client()
    results = []
    total = len(items)
    for idx, item in enumerate(items, start=1):
        uid = str(item["user_id"])
        if uid in checkpoint:
            split_parts = checkpoint[uid]["life_history_parts"]
        else:
            print(f"[{idx}/{total}] processing user_id={uid}")
            split_parts = split_one(client, item["life_history"])
            checkpoint[uid] = {
                "user_id": item["user_id"],
                "life_history_parts": split_parts,
            }
            save_json(args.checkpoint, checkpoint)

        results.append(
            {
                "user_id": item["user_id"],
                "life_history": item["life_history"],
                "life_history_parts": split_parts,
            }
        )

    output_obj = {
        "meta": {
            "source_file": str(args.input),
            "model": MODEL_NAME,
            "schema": [
                "basic_information_and_growth",
                "education_work_and_migration",
                "marriage_family_and_care",
                "community_interaction_and_values",
            ],
            "count": len(results),
        },
        "items": results,
    }
    save_json(args.output, output_obj)
    print(args.output)


if __name__ == "__main__":
    main()
