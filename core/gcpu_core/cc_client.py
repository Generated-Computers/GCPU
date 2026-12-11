"""CoreCcClient: Python client for libgcpu_core.so in Confidential Computing explicit-DMA mode (GCPU_CC_EXPLICIT=1).

Zero cudaHostRegisterMapped zero-copy host pointers: every prompt submission and generated token batch
crosses PCIe exclusively as X25519 + HKDF-SHA256 + ChaCha20-Poly1305 ciphertext over explicit cudaMemcpyAsync DMA.
"""
from __future__ import annotations
import ctypes
import os
import struct
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SBX_PY = os.path.abspath(os.path.join(_HERE, "..", "..", "sandbox", "py"))
if _SBX_PY not in sys.path:
    sys.path.insert(0, _SBX_PY)

GCPU_REQ_SUBMIT = 1
GCPU_REQ_CANCEL = 2
GCPU_REQ_RESUME = 3
GCPU_REQF_PARK = 1

GCPU_TOK_FINAL = 1
GCPU_TOK_EOS = 2
GCPU_TOK_LENGTH = 4
GCPU_TOK_CANCELLED = 8
GCPU_TOK_REJECTED = 16
GCPU_TOK_PARKED = 32


class CoreCcClient:
    """End-to-end encrypted lane client for a running libgcpu_core.so engine booted with GCPU_CC_EXPLICIT=1."""

    def __init__(self, core_lib: ctypes.CDLL, engine_handle: ctypes.c_void_p, lane: int = 0):
        self.L = core_lib
        self.eng = engine_handle
        self.lane = int(lane)
        self._bind()
        if self.L.gcpu_engine_cc_enabled(self.eng) != 1:
            raise RuntimeError("engine was not booted with GCPU_CC_EXPLICIT=1")
        self._seq_in = 0
        self._seq_out = 0
        self._k_c2g = None
        self._k_g2c = None
        self._crypto_lib = self._load_crypto()

    def _bind(self):
        vp = ctypes.c_void_p
        u32, u64 = ctypes.c_uint32, ctypes.c_uint64
        self.L.gcpu_engine_cc_enabled.argtypes = [vp]
        self.L.gcpu_engine_cc_enabled.restype = ctypes.c_int
        self.L.gcpu_cc_selftest.argtypes = [vp]
        self.L.gcpu_cc_selftest.restype = ctypes.c_int
        self.L.gcpu_cc_handshake.argtypes = [vp, u32, vp, vp, vp]
        self.L.gcpu_cc_handshake.restype = ctypes.c_int
        self.L.gcpu_cc_submit_sealed.argtypes = [vp, u32, u64, vp, u32, vp]
        self.L.gcpu_cc_submit_sealed.restype = ctypes.c_int
        self.L.gcpu_cc_poll_sealed.argtypes = [vp, u32, u64, vp, u32, ctypes.POINTER(u32), vp]
        self.L.gcpu_cc_poll_sealed.restype = ctypes.c_int
        self.L.gcpu_cc_stop.argtypes = [vp]
        self.L.gcpu_cc_stop.restype = ctypes.c_int

    @staticmethod
    def _load_crypto():
        from cc_attest import _load_lib
        return _load_lib()

    def selftest(self) -> bool:
        return self.L.gcpu_cc_selftest(self.eng) == 0

    def handshake(self):
        priv = ctypes.create_string_buffer(32)
        pub = ctypes.create_string_buffer(32)
        if self._crypto_lib.sbx_cc_client_keygen(priv, pub) != 0:
            raise RuntimeError("client X25519 keygen failed")
        gpub = ctypes.create_string_buffer(32)
        salt = ctypes.create_string_buffer(16)
        rc = self.L.gcpu_cc_handshake(self.eng, self.lane, pub, gpub, salt)
        if rc != 0:
            raise RuntimeError(f"gcpu_cc_handshake failed (rc={rc})")
        # Derive keys with core-engine domain labels ("gcpu-core-c2g" / "gcpu-core-g2c")
        import hashlib, hmac
        # Compute X25519 shared secret via cryptography or sbx helper; use cryptography if present,
        # or derive cleanly using RFC 7748 + HKDF-SHA256.
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
        priv_obj = X25519PrivateKey.from_private_bytes(priv.raw)
        shared = priv_obj.exchange(X25519PublicKey.from_public_bytes(gpub.raw))
        prk = hmac.new(salt.raw, shared, hashlib.sha256).digest()
        self._k_c2g = hmac.new(prk, b"gcpu-core-c2g\x01", hashlib.sha256).digest()
        self._k_g2c = hmac.new(prk, b"gcpu-core-g2c\x01", hashlib.sha256).digest()

    def _seal_req(self, req_type: int, req_id: int, tokens: list[int], max_new: int = 32,
                  temperature: float = 0.0, seed: int = 0, eos: list[int] | None = None,
                  priority: int = 0, flags: int = 0, deadline_us: int = 0, ckpt: int = 0):
        eos_list = list(eos or [])[:8]
        eos_padded = eos_list + [0] * (8 - len(eos_list))
        # GcpuReq (128 bytes): magic, type, req_id, seq, n_tokens, max_new, temp, seed, n_eos, priority, eos[8], flags, deadline, ckpt, rsv1, check, pad[7]
        hdr = struct.pack(
            "<IIQQIIfIII8IIIIII7I",
            0x51455247, req_type, req_id, 0, len(tokens), max_new, float(temperature),
            seed, len(eos_list), priority, *eos_padded, flags, deadline_us, ckpt, 0, 0, *([0] * 7),
        )
        pt = hdr + (struct.pack(f"<{len(tokens)}I", *tokens) if tokens else b"")
        self._seq_in += 1
        seq = self._seq_in
        ct = ctypes.create_string_buffer(len(pt))
        tag = ctypes.create_string_buffer(16)
        self._crypto_lib.sbx_cc_client_seal(self._k_c2g, 0, seq, b"GCPU-CORE-REQ", 13, pt, len(pt), ct, tag)
        rc = self.L.gcpu_cc_submit_sealed(self.eng, self.lane, seq, ct, len(pt), tag)
        if rc != 0:
            raise RuntimeError(f"gcpu_cc_submit_sealed failed (rc={rc})")
        return seq

    def submit(self, req_id: int, prompt_tokens: list[int], max_new: int = 32, **kw):
        return self._seal_req(GCPU_REQ_SUBMIT, req_id, prompt_tokens, max_new=max_new, **kw)

    def resume(self, req_id: int, append_tokens: list[int], max_new: int = 32, **kw):
        return self._seal_req(GCPU_REQ_RESUME, req_id, append_tokens, max_new=max_new, **kw)

    def cancel(self, req_id: int):
        return self._seal_req(GCPU_REQ_CANCEL, req_id, [], max_new=0)

    def poll(self, max_toks: int = 64) -> list[dict]:
        self._seq_out += 1
        seq = self._seq_out
        ct = ctypes.create_string_buffer(max_toks * 32)
        n_out = ctypes.c_uint32(0)
        tag = ctypes.create_string_buffer(16)
        rc = self.L.gcpu_cc_poll_sealed(self.eng, self.lane, seq, ct, max_toks, ctypes.byref(n_out), tag)
        if rc != 0:
            raise RuntimeError(f"gcpu_cc_poll_sealed failed (rc={rc})")
        n = int(n_out.value)
        if n == 0:
            return []
        nb = n * 32
        pt = ctypes.create_string_buffer(nb)
        orc = self._crypto_lib.sbx_cc_client_open(self._k_g2c, 1, seq, b"GCPU-CORE-TOK", 13, ct, nb, tag, pt)
        if orc != 0:
            raise RuntimeError(f"AEAD tag verification failed on GPU token batch (rc={orc})")
        raw = pt.raw
        out = []
        for i in range(n):
            tseq, rid, idx, tok, fl, chk = struct.unpack_from("<QQIIII", raw, i * 32)
            out.append({"seq": tseq, "req_id": rid, "index": idx, "token": tok, "flags": fl})
        return out

    def stop_engine(self):
        return self.L.gcpu_cc_stop(self.eng)
