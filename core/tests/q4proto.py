"""Chat prompts and encoding shared by the Qwen4 tests (qwen4_smoke.py, qwen4_spec.py, qwen4_spec_vllm.py,
qwen4_resume.py): the Qwen4 chat template with thinking off, as the agent benchmark uses it."""

PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "List five differences between TCP and UDP.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "Write a bash one-liner that counts the lines of every .py file under the current directory, largest first.",
    "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Show the steps.",
    "Give three tips for writing clear commit messages.",
]


def encode_chat(tok, question, system=None):
    """Token ids of one user turn plus the generation prompt (thinking off)."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)
