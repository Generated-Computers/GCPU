"""Qwen4-35B-A3B in plain vLLM (0.32 + Qwen4Exp view of the checkpoint): load, chat, speed at batch 1.

    CUDA_VISIBLE_DEVICES=2,3 venv-vllm032/bin/python tests/qwen4_vllm_smoke.py VIEW_DIR TP [--eager]
"""
import sys, time


def main():
    from vllm import LLM, SamplingParams
    view, tp = sys.argv[1], int(sys.argv[2])
    llm = LLM(model=view, tokenizer=f"{view}/tokenizer-compat", tensor_parallel_size=tp, max_model_len=4096,
              gpu_memory_utilization=0.88, max_num_seqs=16, seed=0, limit_mm_per_prompt={"image": 0, "video": 0},
              enforce_eager="--eager" in sys.argv)
    tok = llm.get_tokenizer()
    qs = ["Explain the KV cache of a transformer in three sentences.", "Write a Python function that reverses a linked list.",
          "What causes the seasons on Earth?"]
    prompts = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False,
                                       enable_thinking=False) for q in qs]
    sp = SamplingParams(temperature=0.0, max_tokens=200)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    for q, o in zip(qs, outs):
        print("Q:", q, "\nA:", repr(o.outputs[0].text[:400]), flush=True)
    for B in (1, 8):
        t = time.time(); o = llm.generate(prompts[:1] * B, SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True), use_tqdm=False)
        dt = time.time() - t; n = sum(len(x.outputs[0].token_ids) for x in o)
        print(f"batch {B}: {n / dt:.1f} tok/s ({dt:.2f} s)", flush=True)


if __name__ == "__main__":
    main()
