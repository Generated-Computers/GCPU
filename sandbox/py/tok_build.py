"""Build the GPU tokenizer tables for a byte-level BPE tokenizer.json (Qwen4).

The pre-tokenizer regex
  (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
only needs five character classes: LM (letter or mark), N, WS (whitespace other
than CR/LF), NL (CR or LF), OTHER.  The class of every codepoint is derived by
probing the HF pre-tokenizer itself, so the table matches its regex engine's
Unicode version exactly.

Output (one binary file, little-endian):
  header  u32 magic 'SBXT', version, vocab, nmerge, hash_cap, vhash_cap, bytes_len, ncls
  cls     u8[0x110000]
  tok_off u32[vocab+1]      token id -> byte range in tok_bytes (raw bytes, not byte-level chars)
  tok_bytes u8[bytes_len]
  mhash   (u64 key, u32 rank, u32 new_id)[hash_cap]    pair (a<<32|b)+1 -> merge; key 0 = empty
  vhash   (u64 h, u32 id, u32 pad)[vhash_cap]          FNV-1a of token bytes -> id (ignore_merges)
  byte_id u32[256]          byte -> base token id
"""
import json
import struct
import sys

import numpy as np

LM, N, WS, NL, OTHER = 0, 1, 2, 3, 4


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def probe_classes(tk):
    pre = tk.pre_tokenizer
    cls = np.full(0x110000, OTHER, np.uint8)
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    def pt(s):   # pieces as text (undo the byte-level mapping)
        return [bytes(u2b[ch] for ch in p).decode("utf-8") for p, _ in pre.pre_tokenize_str(s)]

    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        t1 = pt("a" + c + "a")
        if len(t1) == 1:
            cls[cp] = LM
            continue
        t2 = pt("!" + c + "!")
        if len(t2) == 1:
            cls[cp] = OTHER
            continue
        if t2[0] == "!" + c:
            cls[cp] = NL
            continue
        if c == " ":
            cls[cp] = WS
            continue
        t3 = pt(c + c)
        cls[cp] = WS if len(t3) == 1 else N
    return cls


def fnv(b):
    h = 0xcbf29ce484222325
    for x in b:
        h ^= x
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h or 1


def mix64(k):
    k ^= k >> 33
    k = (k * 0xff51afd7ed558ccd) & 0xFFFFFFFFFFFFFFFF
    k ^= k >> 33
    k = (k * 0xc4ceb9fe1a85ec53) & 0xFFFFFFFFFFFFFFFF
    k ^= k >> 33
    return k


def main(tok_json, out):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tok_json)
    j = json.load(open(tok_json))
    m = j["model"]
    assert m["type"] == "BPE" and m.get("ignore_merges") in (True, False)
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    vocab = m["vocab"]
    V = max(vocab.values()) + 1
    for a in j["added_tokens"]:
        V = max(V, a["id"] + 1)
    tokb = [b""] * V
    for s, i in vocab.items():
        tokb[i] = bytes(u2b[ch] for ch in s)
    for a in j["added_tokens"]:   # special tokens: bytes for detokenization only (never produced by encode)
        tokb[a["id"]] = a["content"].encode()
    off = np.zeros(V + 1, np.uint32)
    for i, b in enumerate(tokb):
        off[i + 1] = off[i] + len(b)
    allb = b"".join(tokb)
    merges = m["merges"]
    nm = len(merges)
    cap = 1
    while cap < 2 * nm:
        cap *= 2
    mh = np.zeros(cap, dtype=[("k", "<u8"), ("rank", "<u4"), ("id", "<u4")])
    for r, mg in enumerate(merges):
        a, b = mg.split(" ") if isinstance(mg, str) else mg
        ka, kb = vocab[a], vocab[b]
        key = ((ka << 32) | kb) + 1      # +1: pair (0, 0) must not look like an empty slot
        nid = vocab[a + b]
        h = mix64(key) & (cap - 1)
        while mh["k"][h] != 0:
            h = (h + 1) & (cap - 1)
        mh[h] = (key, r, nid)
    vcap = 1
    while vcap < 2 * len(vocab):
        vcap *= 2
    vh = np.zeros(vcap, dtype=[("h", "<u8"), ("id", "<u4"), ("pad", "<u4")])
    for s, i in vocab.items():
        hv = fnv(tokb[i])
        h = mix64(hv) & (vcap - 1)
        while vh["h"][h] != 0:
            h = (h + 1) & (vcap - 1)
        vh[h] = (hv, i, 0)
    byte_id = np.array([vocab[b2u[x]] for x in range(256)], np.uint32)
    print("probing character classes ...", flush=True)
    cls = probe_classes(tk)
    print("classes:", np.bincount(cls, minlength=5).tolist(), "(LM, N, WS, NL, OTHER)")
    with open(out, "wb") as f:
        f.write(struct.pack("<8I", 0x54584253, 1, V, nm, cap, vcap, len(allb), 5))
        f.write(cls.tobytes())
        f.write(off.tobytes())
        f.write(allb)
        pad = (-f.tell()) % 8
        f.write(b"\0" * pad)
        f.write(mh.tobytes())
        f.write(vh.tobytes())
        f.write(byte_id.tobytes())
    print("wrote", out, "vocab", V, "merges", nm, "ignore_merges", m.get("ignore_merges"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
