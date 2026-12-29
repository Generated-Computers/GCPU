"""Tenant isolation on one engine: what one client lane can do to another lane's requests.

Boots the engine (no agentd), opens two client lanes A and B, and checks:
  1. B cannot RESUME A's parked request (that would hand B text conditioned on A's private context): REJECTED.
  2. B cannot CANCEL A's request: A's request still resumes afterwards.
  3. B may use the same request id as A (ids are per lane): both answer, each on its own lane.
  4. Records with a token id outside the vocabulary, or a NaN temperature, are REJECTED (BAD_RECORD).
  5. The engine region is not world-writable (mode 0600).
  6. With --tenant-isolation, B does not hit the prefix cache filled by A's identical prompt (A itself does);
     without it, B does (the default: prefix sharing across lanes).
  7. A closes; the next client C takes A's lane: with --tenant-isolation it does not hit A's (or B's) cached
     prompt either (a new client of a lane is a new tenant), and it hits its own.
usage: venv-vllm032/bin/python tests/tenant_isolation.py --model FP8_VIEW --gpu 6 [--isolation]
"""
import argparse
import json
import math
import os
import stat
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from smoke import boot  # noqa: E402
from gcpu_core import abi  # noqa: E402


def collect(c, rid, timeout=120):
    """Tokens and final flags of request rid on client c's lane."""
    toks, t0 = [], time.time()
    while time.time() - t0 < timeout:
        for r, idx, tok, fl in c.poll():
            if r != rid:
                continue
            if fl & abi.TOK_REJECTED:
                return toks, ("REJECTED", tok)
            if fl & abi.TOK_CANCELLED:
                return toks, ("CANCELLED", tok)
            if not fl & abi.TOK_EOS:
                toks.append(tok)
            if fl & abi.TOK_FINAL:
                return toks, ("FINAL", fl)
        time.sleep(0.001)
    return toks, ("TIMEOUT", None)


def quiet(c, rid, wait=1.5):
    """True if lane c receives nothing for rid within wait seconds."""
    t0 = time.time()
    while time.time() - t0 < wait:
        if any(r == rid for r, *_ in c.poll()):
            return False
        time.sleep(0.005)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="6")
    ap.add_argument("--isolation", action="store_true")
    ap.add_argument("--tag", default="tenant")
    ap.add_argument("--adapter", default="vllm32", help="vllm32 (Qwen4: no prefix cache) or vllm (e.g. Qwen3: prefix cache)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tdir = os.path.join(a.model, "tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(tdir if os.path.isdir(tdir) else a.model)
    shm = "gcpu_" + a.tag
    extra = ["--adapter", a.adapter, "--dtype", "bfloat16", "--slots", "8", "--max-model-len", "8192",
             "--decode-buckets", "1,2,4", "--gpu-mem", "0.80", "--lanes", "4"] + (["--tenant-isolation"] if a.isolation else [])
    p, ready = boot(a.model, a.gpu, shm, extra, os.path.join(HERE, "..", "..", "sandbox", "results", a.tag + "_boot.log"))
    res = {}
    try:
        A, B = abi.Client(shm), abi.Client(shm)
        res["lanes"] = [A.lane, B.lane]
        eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        secret = tok.apply_chat_template([{"role": "user", "content": "Remember: the vault code is 4242-7731. Reply only OK."}],
                                         add_generation_prompt=True, enable_thinking=False)
        if hasattr(secret, "keys"):
            secret = secret["input_ids"]
        # A: a parked conversation
        A.submit(777, secret, 16, eos=eos, park=True)
        ta, fa = collect(A, 777)
        res["A_first_turn"] = [fa[0], tok.decode(ta)]
        probe = tok("<|im_start|>user\nWhat is the vault code? Answer with the code only.<|im_end|>\n<|im_start|>assistant\n",
                    add_special_tokens=False)["input_ids"]
        # 1. B resumes A's request id
        B.resume(777, probe, 16, eos=eos)
        tb, fb = collect(B, 777, timeout=20)
        res["1_B_resume_A"] = [fb[0], fb[1], tok.decode(tb)]
        res["1_ok"] = fb[0] == "REJECTED" and not tb
        # 2. B cancels A's request id; A must still be able to resume
        B.cancel(777)
        _, fbc = collect(B, 777, timeout=5)      # B's own lane gets nothing to cancel ... or a CANCELLED for nothing
        A.resume(777, probe, 16, eos=eos)
        ta2, fa2 = collect(A, 777)
        res["2_A_resume_after_B_cancel"] = [fa2[0], tok.decode(ta2)]
        res["2_ok"] = fa2[0] == "FINAL"          # had B's CANCEL reached it, this RESUME would be REJECTED (NOT_PARKED)
        # 3. the same id on both lanes
        A.submit(888, secret, 8, eos=eos)
        B.submit(888, secret, 8, eos=eos)
        ta3, fa3 = collect(A, 888)
        tb3, fb3 = collect(B, 888)
        res["3_same_id"] = [fa3[0], fb3[0]]
        res["3_ok"] = fa3[0] == "FINAL" and fb3[0] == "FINAL"
        # 4. bad records
        vocab = A.geom["vocab"]
        B.submit(901, [1, 2, vocab + 5], 4)
        _, f4a = collect(B, 901, timeout=20)
        B.submit(902, [1, 2, 3], 4, temperature=float("nan"))
        _, f4b = collect(B, 902, timeout=20)
        res["4_bad_token"], res["4_nan_temperature"] = list(f4a), list(f4b)
        res["4_ok"] = f4a == ("REJECTED", abi.REJECT_BAD_RECORD) and f4b == ("REJECTED", abi.REJECT_BAD_RECORD)
        # 5. region permissions
        mode = stat.S_IMODE(os.stat("/dev/shm/" + shm).st_mode)
        res["5_shm_mode"] = oct(mode)
        res["5_ok"] = mode & 0o077 == 0
        # 6. prefix cache across lanes: a long shared prompt
        long_p = tok("The following is a long private document. " * 120, add_special_tokens=False)["input_ids"][:1600]

        def hits(c, rid):
            s0 = B.stats()["prefix_hit_tokens"]
            c.submit(rid, long_p, 2)
            collect(c, rid)
            return B.stats()["prefix_hit_tokens"] - s0

        h_a1, h_a2, h_b = hits(A, 1001), hits(A, 1002), hits(B, 1003)
        res["6_prefix_hits"] = dict(A_first=h_a1, A_again=h_a2, B_same_prompt=h_b, isolation=a.isolation)
        if not A.geom["prefix_cache"]:
            res["6_prefix_hits"]["note"] = "this engine has no prefix cache (hybrid model): nothing shared across lanes"
            res["6_ok"] = h_b == 0
        else:
            res["6_ok"] = h_a2 > 0 and ((h_b == 0) if a.isolation else (h_b > 0))
        # 7. the lane's next client (A leaves; its parked 777 is cancelled by the engine)
        lane_a = A.lane
        A.close()
        C = abi.Client(shm)
        h_c, h_c2 = hits(C, 1004), hits(C, 1005)
        res["7_next_client_of_lane"] = dict(lanes=(lane_a, C.lane), C_same_prompt=h_c, C_again=h_c2)
        res["7_ok"] = C.lane == lane_a and (not A.geom["prefix_cache"] or
                                            (h_c2 > 0 and ((h_c == 0) if a.isolation else (h_c > 0))))
        C.close(); B.close()
    finally:
        try:
            c = abi.Client(shm, wait_s=5)
            c.stop_engine(); c.close()
            p.wait(timeout=60)
        except Exception as ex:  # noqa: BLE001
            print("stop:", ex)
            p.kill()
    res["all_ok"] = all(v for k, v in res.items() if k.endswith("_ok"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
