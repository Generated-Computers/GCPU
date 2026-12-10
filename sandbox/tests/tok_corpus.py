"""Dump a corpus (trace texts + fuzz) with expected ids from the host build (== HF, see tok_diff.py)."""
import ctypes, random, struct, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import tok_diff
L = ctypes.CDLL(sys.argv[1]); assert L.sbx_host_load(sys.argv[2].encode()) == 0
texts = list(tok_diff.corpus(sys.argv[3])) + list(tok_diff.fuzz(random.Random(1), int(sys.argv[5])))
texts += [" " * 5000 + "x", "a" * 20000, "\n" * 3000, "0" * 1000, "ab" * 8000, "😀" * 3000]
with open(sys.argv[4], "wb") as f:
    f.write(struct.pack("<I", len(texts)))
    for t in texts:
        b = t.encode()
        out = np.zeros(len(b) + 8, np.int32)
        n = L.sbx_host_encode(b, len(b), out.ctypes.data_as(ctypes.c_void_p))
        f.write(struct.pack("<I", len(b))); f.write(b); f.write(struct.pack("<I", n)); f.write(out[:n].tobytes())
print("texts", len(texts))
