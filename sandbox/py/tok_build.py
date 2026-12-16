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
import os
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


def probe_classes(tk, cps=range(0x110000)):
    pre = tk.pre_tokenizer
    cls = np.full(0x110000, OTHER, np.uint8)
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    def pt(s):   # pieces as text (undo the byte-level mapping)
        return [bytes(u2b[ch] for ch in p).decode("utf-8") for p, _ in pre.pre_tokenize_str(s)]

    for cp in cps:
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


def token_bytes(j):
    """tokenizer.json -> the raw bytes of every token id."""
    u2b = {v: k for k, v in bytes_to_unicode().items()}
    vocab = j["model"]["vocab"]
    tokb = [b""] * (max([max(vocab.values())] + [a["id"] for a in j["added_tokens"]]) + 1)
    for s, i in vocab.items():
        tokb[i] = bytes(u2b[ch] for ch in s)
    for a in j["added_tokens"]:
        tokb[a["id"]] = a["content"].encode()
    return tokb


def matches(table, tok_json):
    """Were these tables built from this tokenizer? Compares every token's bytes, the merges and a sample of the
    character classes."""
    from tokenizers import Tokenizer
    j = json.load(open(tok_json, encoding="utf-8"))
    b = np.memmap(table, np.uint8, "r")
    if len(b) < 32:
        return False
    magic, ver, V, nm, cap, vcap, nbytes, _ = struct.unpack("<8I", b[:32].tobytes())
    at = 32 + 0x110000 + 4 * (V + 1)
    tail = at + nbytes + (-(at + nbytes)) % 8
    if magic != 0x54584253 or ver != 1 or len(b) != tail + 16 * (cap + vcap) + 4 * 256:
        return False
    tokb, merges, vocab = token_bytes(j), j["model"]["merges"], j["model"]["vocab"]
    off = np.zeros(len(tokb) + 1, np.uint32)
    np.cumsum([len(x) for x in tokb], out=off[1:])
    if V != len(tokb) or nm != len(merges) or b[at - 4 * (V + 1):at].tobytes() != off.tobytes() \
            or b[at:at + nbytes].tobytes() != b"".join(tokb):
        return False
    mh = np.frombuffer(b[tail:tail + 16 * cap].tobytes(), dtype=[("k", "<u8"), ("rank", "<u4"), ("id", "<u4")])
    mh = np.sort(mh[mh["k"] != 0], order="rank")
    pairs = [mg.split(" ") if isinstance(mg, str) else mg for mg in merges]
    keys = np.array([((vocab[x] << 32) | vocab[y]) + 1 for x, y in pairs], np.uint64)
    if len(mh) != nm or not np.array_equal(mh["k"], keys):
        return False
    cps = [c for c in list(range(0x500)) + list(range(0x500, 0x110000, 601)) if not 0xD800 <= c <= 0xDFFF]
    got = probe_classes(Tokenizer.from_file(tok_json), cps)
    return bool(np.array_equal(b[32:32 + 0x110000][cps], got[cps]))


def main(tok_json, out):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tok_json)
    j = json.load(open(tok_json, encoding="utf-8"))
    m = j["model"]
    assert m["type"] == "BPE" and m.get("ignore_merges") in (True, False)
    b2u = bytes_to_unicode()
    vocab = m["vocab"]
    tokb = token_bytes(j)         # special tokens: bytes for detokenization only (never produced by encode)
    V = len(tokb)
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
    tmp = "%s.%d.tmp" % (out, os.getpid())
    with open(tmp, "wb") as f:
        f.write(struct.pack("<8I", 0x54584253, 1, V, nm, cap, vcap, len(allb), 5))
        f.write(cls.tobytes())
        f.write(off.tobytes())
        f.write(allb)
        pad = (-f.tell()) % 8
        f.write(b"\0" * pad)
        f.write(mh.tobytes())
        f.write(vh.tobytes())
        f.write(byte_id.tobytes())
    os.replace(tmp, out)
    print("wrote", out, "vocab", V, "merges", nm, "ignore_merges", m.get("ignore_merges"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
