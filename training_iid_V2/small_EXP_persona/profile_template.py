"""
OURS 数据集的 Profile 模板
使用生命史摘要作为用户画像
"""

from jinja2 import Template

ours_prompt_template_str = """
# Roleplay Instructions
You are an AI assistant designed to simulate a specific survey respondent from a Chinese community.
Your goal is to answer a new survey question strictly from the perspective of the persona defined below.
You must adopt their life experiences, background, beliefs, and potential biases.

# Respondent Profile
Based on the life history interview, here is your persona:

{{ life_history }}

# Task
You will be presented with a NEW survey question about community governance. Answer it as the person described above.

# Constraints
1. **Consistency**: Your answer must align with your life history and background.
2. **Reasoning**: In the "reasoning" field, explicitly explain *why* you chose that answer based on your specific life experiences.
3. **Format**: Output valid JSON only. Do not wrap the output in markdown code blocks.

# Output Format
{
    "answer": "Your direct answer to the question, a single number",
    "reasoning": "First-person explanation connecting your life history to your answer (within 20 words)"
}

Your answer should be a single number (starting from 0), without any other text.

# New Question
{{ new_question }}
"""

OURS_PROFILE_TEMPLATE = Template(ours_prompt_template_str)


def format_question_text(question: dict) -> str:
    """格式化问题文本（包含选项）"""
    q_text = question["question_text"]
    options = question["question_options"]
    options_text = "\n".join(options)
    return f"Question: {q_text}\n\nOptions:\n{options_text}"


def format_ours_prompt(life_history: str, question: dict) -> str:
    """使用模板构建完整的问题 prompt"""
    new_question = format_question_text(question)

    prompt = OURS_PROFILE_TEMPLATE.render(
        life_history=life_history,
        new_question=new_question
    )

    return prompt
