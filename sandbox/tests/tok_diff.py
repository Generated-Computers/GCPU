"""Differential test: sbx_tok (C++, host build) vs HF tokenizers with
encode_special_tokens=True (special-token strings in text stay text).

Corpus: every tool output, tool argument and message text in the normalized
traces, plus a Unicode fuzzer aimed at the pre-tokenizer's class boundaries.
usage: python tok_diff.py TOKENIZER_JSON SBXT LIB SESSIONS_JSONL [n_fuzz]
"""
import ctypes
import json
import random
import sys
import time

import numpy as np
from tokenizers import Tokenizer


def corpus(path):
    for line in open(path):
        s = json.loads(line)
        for m in s["messages"]:
            c = m.get("content")
            if isinstance(c, str) and c:
                yield c
            r = m.get("reasoning_content")
            if isinstance(r, str) and r:
                yield r
        for c in s["calls"]:
            for v in c["args"].values():
                if isinstance(v, str) and v:
                    yield v


def fuzz(rng, n):
    pools = ["abcXYZ", "0123456789", " ", "\t", "\n", "\r", "\r\n", "'", "'s", "'S", "'ll", "'re", "'ſ", "!?.,;:-_/\\()[]{}<>\"",
             "é", "ü", "́", "̈", "中文字", "日本語", "한국어", "　", " ", " ", "\u0085", "\u000b", "\u000c",
             "😀", "👍🏽", "‍", "﻿", "١٢٣", "Ⅻ", "½", "²", "ß", "ǅ", "\U0001F600", "𝔘𝔫𝔦", "กิ", "ـ",
             "<|im_start|>", "<tool_call>", "</think>", "    ", "\n\n", "  \n  ", "\t\t", "==", "...", "--", "####"]
    for _ in range(n):
        k = rng.randint(1, 60)
        yield "".join(rng.choice(pools) for _ in range(k))


def main(tok_json, sbxt, lib, sessions, n_fuzz=200000):
    tk = Tokenizer.from_file(tok_json)
    tk.encode_special_tokens = True
    L = ctypes.CDLL(lib)
    assert L.sbx_host_load(sbxt.encode()) == 0, "table load failed"
    L.sbx_host_encode.restype = ctypes.c_int
    texts = list(corpus(sessions))
    rng = random.Random(0)
    texts += list(fuzz(rng, int(n_fuzz)))
    texts += [" " * 5000 + "x", "a" * 20000, "\n" * 3000, "0" * 1000, "ab" * 8000, "😀" * 3000]
    nbytes = sum(len(t.encode()) for t in texts)
    print("texts %d, %.1f MB" % (len(texts), nbytes / 1e6), flush=True)
    bad = 0
    ntok = 0
    t_hf = t_sbx = 0.0
    for t in texts:
        b = t.encode("utf-8", "surrogatepass")
        try:
            b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        t0 = time.perf_counter()
        ref = tk.encode(t, add_special_tokens=False).ids
        t1 = time.perf_counter()
        out = np.zeros(len(b) + 8, np.int32)
        n = L.sbx_host_encode(b, len(b), out.ctypes.data_as(ctypes.c_void_p))
        t2 = time.perf_counter()
        t_hf += t1 - t0
        t_sbx += t2 - t1
        ntok += len(ref)
        if list(out[:n]) != ref:
            bad += 1
            if bad <= 5:
                got = list(out[:n])
                k = next((i for i in range(min(len(got), len(ref))) if got[i] != ref[i]), min(len(got), len(ref)))
                print("MISMATCH len %d at %d: text %r\n  ref %s\n  got %s" % (
                    len(t), k, t[max(0, k - 20):k + 40][:120], ref[max(0, k - 3):k + 5], got[max(0, k - 3):k + 5]))
    print("exact: %d/%d texts (%d mismatches), %d tokens; host time sbx %.2fs vs HF %.2fs" % (
        len(texts) - bad, len(texts), bad, ntok, t_sbx, t_hf))
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(*sys.argv[1:]) else 0)
