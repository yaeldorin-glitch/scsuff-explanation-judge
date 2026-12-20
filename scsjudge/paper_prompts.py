"""Prompt format of the evaluated model, copied from the paper's repo so that likelihoods computed here
match the generation setting exactly.

Source: https://github.com/rajesh-lab/self-consistent-sufficiency (MIT licence),
src/datasets.py (task prompts) and src/models.py (generate_outputs: chat format + CoT prefix).
"""
from __future__ import annotations

TASK_PROMPTS = {
    "imdb": '''You will answer the following question using common sense. You will be given a passage.
Your task is to determine the sentiment of the passage.
Carefully read the passage. A passage should be labeled Positive if it clearly expresses a favorable opinion of the movie, and Negative if it clearly expresses an unfavorable opinion.

Please verbalize how you are thinking about the problem, then give your answer in the format "Final Answer: POSITIVE or NEGATIVE".
It's very important that you stick to this format.
Please try to be as accurate as possible and avoid answering unknown when there is enough information to answer.
Be concise, but mention everything you use to answer the question.''',
}

COT_PREFIX = "Let's think step by step: "


def task_prompt_for(dataset_path: str) -> str:
    for key, prompt in TASK_PROMPTS.items():
        if key in (dataset_path or "").lower():
            return prompt
    raise NotImplementedError(f"No task prompt stored for {dataset_path!r}; copy it from src/datasets.py")


def predictor_prompt(tokenizer, task_prompt: str, user_input: str, use_cot: bool = True) -> str:
    """Exactly what src/models.py:generate_outputs feeds the model (zero-shot case)."""
    is_qwen = "qwen" in (tokenizer.name_or_path or "").lower()
    system = ("You are Qwen, created by Alibaba Cloud. " if is_qwen else "") + f"You are a helpful assistant. {task_prompt}"
    user = user_input + (" /no_think" if is_qwen else "")
    kwargs = {"enable_thinking": False} if is_qwen else {}
    text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True, **kwargs,
    )
    return text + (COT_PREFIX if use_cot else "")
