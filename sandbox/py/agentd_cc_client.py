"""End-to-end encrypted clients for GCPU Confidential Computing explicit-DMA mode (GCPU_CC_EXPLICIT=1).

Provides:
  - AgentdCcClient: sealed task submission (prompt tokens + workspace files) and sealed event polling
    for agentd.cu in HBM-only CC mode (zero /dev/shm, zero cudaHostRegisterMapped, forced gpu_only=1).
    Works both in-process (ctypes directly against libsbx_agentd*.so) and remotely over HTTP (/v1/cc/agent/*).
  - RemoteCoreCcClient: sealed LLM prompt submission and sealed token polling over HTTP (/v1/cc/llm/*),
    where the HTTP server never sees a single plaintext token ID or prompt byte.
"""
from __future__ import annotations
import base64
import ctypes
import hashlib
import hmac
import json
import os
import struct
import sys
import urllib.error
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(_HERE, "frontend")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agentd_host as ah


def _seal(key: bytes, direction: int, seq: int, aad: bytes, pt: bytes) -> tuple[bytes, bytes]:
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    nonce = struct.pack("<BBBBQ", direction, 0, 0, 0, seq)
    out = ChaCha20Poly1305(key).encrypt(nonce, pt, aad)
    return out[:-16], out[-16:]


def _open(key: bytes, direction: int, seq: int, aad: bytes, ct: bytes, tag: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
    nonce = struct.pack("<BBBBQ", direction, 0, 0, 0, seq)
    return ChaCha20Poly1305(key).decrypt(nonce, ct + tag, aad)


def _x25519_keygen() -> tuple[bytes, bytes]:
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
    priv = X25519PrivateKey.generate()
    return (
        priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()),
        priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw),
    )


def _x25519_hkdf(priv_bytes: bytes, gpu_pub_bytes: bytes, salt_bytes: bytes,
                 c2g_label: bytes, g2c_label: bytes) -> tuple[bytes, bytes]:
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    priv = X25519PrivateKey.from_private_bytes(priv_bytes)
    shared = priv.exchange(X25519PublicKey.from_public_bytes(gpu_pub_bytes))
    prk = hmac.new(salt_bytes, shared, hashlib.sha256).digest()
    k_c2g = hmac.new(prk, c2g_label + b"\x01", hashlib.sha256).digest()
    k_g2c = hmac.new(prk, g2c_label + b"\x01", hashlib.sha256).digest()
    return k_c2g, k_g2c


def _http_post_json(base_url: str, path: str, payload: dict, api_key: str | None = None,
                    test_client=None, timeout: float = 120.0) -> dict:
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    if test_client is not None:
        r = test_client.post(path, json=payload, headers=hdrs)
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code} on {path}: {r.text}")
        return r.json()
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} on {path}: {e.read().decode('utf-8', 'replace')}") from None


class AgentdCcClient:
    """E2E encrypted client for GPU-resident agentd in HBM-only CC explicit-DMA mode."""

    def __init__(self, *, agentd_lib=None, agentd_handle=None, base_url: str | None = None,
                 api_key: str | None = None, test_client=None):
        self.L = agentd_lib
        self.h = agentd_handle
        self.base_url = base_url
        self.api_key = api_key
        self.test_client = test_client
        self._seq_in = 0
        self._seq_out = 0
        self._k_c2g: bytes | None = None
        self._k_g2c: bytes | None = None
        if self.L is not None:
            self._bind()
            if self.L.agentd_cc_enabled(self.h) != 1:
                raise RuntimeError("agentd was not booted with GCPU_CC_EXPLICIT=1 / AGENTD_CC_EXPLICIT=1")

    def _bind(self):
        vp = ctypes.c_void_p
        u32, u64 = ctypes.c_uint32, ctypes.c_uint64
        self.L.agentd_cc_enabled.argtypes = [vp]
        self.L.agentd_cc_enabled.restype = ctypes.c_int
        self.L.agentd_cc_selftest.argtypes = [vp]
        self.L.agentd_cc_selftest.restype = ctypes.c_int
        self.L.agentd_cc_handshake.argtypes = [vp, vp, vp, vp]
        self.L.agentd_cc_handshake.restype = ctypes.c_int
        self.L.agentd_cc_submit_sealed.argtypes = [vp, u64, vp, u32, vp]
        self.L.agentd_cc_submit_sealed.restype = ctypes.c_int
        self.L.agentd_cc_poll_sealed.argtypes = [
            vp, u64, u32, vp, u32, ctypes.POINTER(u32), ctypes.POINTER(u32), vp,
        ]
        self.L.agentd_cc_poll_sealed.restype = ctypes.c_int
        self.L.agentd_cc_stop.argtypes = [vp]
        self.L.agentd_cc_stop.restype = ctypes.c_int
        self.L.agentd_cc_stats.argtypes = [vp, ctypes.POINTER(u64), ctypes.POINTER(u64)]
        self.L.agentd_cc_stats.restype = ctypes.c_int

    def selftest(self) -> bool:
        if self.L is None:
            return True
        return self.L.agentd_cc_selftest(self.h) == 0

    def handshake(self):
        priv_b, pub_b = _x25519_keygen()
        if self.L is not None:
            gpub = ctypes.create_string_buffer(32)
            salt = ctypes.create_string_buffer(16)
            rc = self.L.agentd_cc_handshake(self.h, pub_b, gpub, salt)
            if rc != 0:
                raise RuntimeError(f"agentd_cc_handshake failed (rc={rc})")
            gpub_b, salt_b = gpub.raw, salt.raw
        else:
            d = _http_post_json(
                self.base_url, "/v1/cc/agent/handshake",
                {"client_pub_b64": base64.b64encode(pub_b).decode("ascii")},
                api_key=self.api_key, test_client=self.test_client,
            )
            gpub_b = base64.b64decode(d["gpu_pub_b64"])
            salt_b = base64.b64decode(d["salt_b64"])
        self._k_c2g, self._k_g2c = _x25519_hkdf(
            priv_b, gpub_b, salt_b, b"gcpu-agentd-c2g", b"gcpu-agentd-g2c"
        )
        self._seq_in = 0
        self._seq_out = 0

    def pack_task(self, task_id: int, prompt_ids: list[int], files: dict,
                  profile: str = "gpu-only", allow: str = ah.DEFAULT_ALLOW,
                  max_new: int = 2048, prefix_len: int = 0, skills: dict | None = None,
                  temperature: float = 0.0, seed: int = 0) -> bytes:
        files_d = dict(files or {})
        for name, text in (skills or {}).items():
            files_d["\x00skills/%s/SKILL.md" % name] = text.encode() if isinstance(text, str) else text
        files_b = {k: (v.encode("utf-8") if isinstance(v, str) else bytes(v)) for k, v in files_d.items()}
        img = ah.ws_image(files_b)
        body = struct.pack("<%di" % len(prompt_ids), *prompt_ids) + img
        al = allow.encode("utf-8")[:1023]
        t_milli = min(0xFFFF, max(0, int(round(float(temperature) * 1000.0))))
        sample = (((int(seed) & 0xFFFF) << 16) | t_milli) if (t_milli or seed) else 0
        hdr = struct.pack(
            "<QQ10IIIIIII", 0, task_id, *ah.PROFILES[profile],
            max_new, len(prompt_ids), len(img), len(al), prefix_len, sample,
        )
        return hdr + al.ljust(1024, b"\x00") + body

    def submit_sealed_raw(self, seq: int, ct: bytes, tag: bytes) -> int:
        if self.L is not None:
            return int(self.L.agentd_cc_submit_sealed(self.h, seq, ct, len(ct), tag))
        _http_post_json(
            self.base_url, "/v1/cc/agent/submit_sealed",
            {
                "seq": int(seq),
                "ct_b64": base64.b64encode(ct).decode("ascii"),
                "tag_b64": base64.b64encode(tag).decode("ascii"),
            },
            api_key=self.api_key, test_client=self.test_client,
        )
        return 0

    def submit(self, task_id: int, prompt_ids: list[int], files: dict, **kw) -> int:
        pt = self.pack_task(task_id, prompt_ids, files, **kw)
        self._seq_in += 1
        seq = self._seq_in
        ct_b, tag_b = _seal(self._k_c2g, 0, seq, b"GCPU-AGD-TASK", pt)
        rc = self.submit_sealed_raw(seq, ct_b, tag_b)
        if rc != 0:
            raise RuntimeError(f"agentd_cc_submit_sealed failed (rc={rc})")
        return seq

    def poll_events(self, max_ev: int = 64, out_cap: int = 2 << 20) -> list[dict]:
        self._seq_out += 1
        seq = self._seq_out
        if self.L is not None:
            ct = ctypes.create_string_buffer(out_cap)
            n_ev = ctypes.c_uint32(0)
            ct_len = ctypes.c_uint32(0)
            tag = ctypes.create_string_buffer(16)
            rc = self.L.agentd_cc_poll_sealed(
                self.h, seq, max_ev, ct, out_cap, ctypes.byref(n_ev), ctypes.byref(ct_len), tag,
            )
            if rc != 0:
                raise RuntimeError(f"agentd_cc_poll_sealed failed (rc={rc})")
            if n_ev.value == 0 or ct_len.value == 0:
                self._seq_out -= 1  # unused seq
                return []
            ct_b, tag_b = ct.raw[:ct_len.value], tag.raw
        else:
            d = _http_post_json(
                self.base_url, "/v1/cc/agent/poll_sealed",
                {"seq": int(seq), "max_ev": int(max_ev)},
                api_key=self.api_key, test_client=self.test_client,
            )
            if int(d.get("n_ev", 0)) == 0:
                self._seq_out -= 1
                return []
            ct_b = base64.b64decode(d["ct_b64"])
            tag_b = base64.b64decode(d["tag_b64"])

        raw = _open(self._k_g2c, 1, seq, b"GCPU-AGD-EVNT", ct_b, tag_b)
        (count,) = struct.unpack_from("<I", raw, 0)
        off = 4
        out = []
        for _ in range(count):
            _, task, kind, turn, call, place, verdict, ex, n, total = struct.unpack_from("<QQIIIIIiII", raw, off)
            off += ah.EV_HDR
            payload = raw[off:off + n]
            off += n
            parent = (task >> 8) & ((1 << 55) - 1) if task >> 63 else None
            out.append(dict(
                task=parent if parent is not None else task,
                sub=task if parent is not None else None,
                kind=ah.EV_KIND.get(kind, kind),
                turn=turn, call=call,
                place=ah.PLACE.get(place, place),
                verdict=ah.VERDICT.get(verdict, verdict),
                exit=ex, total=total, payload=payload,
            ))
        return out

    def stats(self) -> dict:
        if self.L is None:
            raise RuntimeError("stats() requires direct handle or GET /v1/cc/agent/stats")
        arr = (ctypes.c_uint64 * len(ah.STATS))()
        hb = ctypes.c_uint64(0)
        rc = self.L.agentd_cc_stats(self.h, arr, ctypes.byref(hb))
        if rc != 0:
            raise RuntimeError(f"agentd_cc_stats failed (rc={rc})")
        return dict(zip(ah.STATS, [int(x) for x in arr]), heartbeat=int(hb.value))

    def stop(self):
        if self.L is not None:
            return self.L.agentd_cc_stop(self.h)


class RemoteCoreCcClient:
    """HTTP client for sealed raw LLM inference (/v1/cc/llm/*) with zero plaintext on the server."""

    def __init__(self, base_url: str, lane: int = 1, api_key: str | None = None, test_client=None):
        self.base_url = base_url
        self.lane = int(lane)
        self.api_key = api_key
        self.test_client = test_client
        self._seq_in = 0
        self._seq_out = 0
        self._k_c2g: bytes | None = None
        self._k_g2c: bytes | None = None

    def handshake(self):
        priv_b, pub_b = _x25519_keygen()
        d = _http_post_json(
            self.base_url, "/v1/cc/llm/handshake",
            {"lane": self.lane, "client_pub_b64": base64.b64encode(pub_b).decode("ascii")},
            api_key=self.api_key, test_client=self.test_client,
        )
        self._k_c2g, self._k_g2c = _x25519_hkdf(
            priv_b, base64.b64decode(d["gpu_pub_b64"]), base64.b64decode(d["salt_b64"]),
            b"gcpu-core-c2g", b"gcpu-core-g2c",
        )
        self._seq_in = 0
        self._seq_out = 0

    def submit(self, req_id: int, prompt_tokens: list[int], max_new: int = 32,
               temperature: float = 0.0, seed: int = 0, eos: list[int] | None = None,
               top_k: int = 0, top_p: float = 1.0):
        eos_list = list(eos or [])[:8]
        eos_padded = eos_list + [0] * (8 - len(eos_list))
        tk = max(0, min(int(top_k or 0), 65535))
        tp_q16 = 0 if (top_p is None or float(top_p) >= 1.0) else max(1, min(65534, int(round(float(top_p) * 65535.0))))
        top_kp = (tk & 0xFFFF) | ((tp_q16 & 0xFFFF) << 16)
        hdr = struct.pack(
            "<IIQQIIfIII8IIIIII7I",
            0x51455247, 1, req_id, 0, len(prompt_tokens), max_new, float(temperature),
            seed, len(eos_list), 0, *eos_padded, 0, 0, 0, top_kp, 0, *([0] * 7),
        )
        pt = hdr + (struct.pack(f"<{len(prompt_tokens)}I", *prompt_tokens) if prompt_tokens else b"")
        self._seq_in += 1
        seq = self._seq_in
        ct_b, tag_b = _seal(self._k_c2g, 0, seq, b"GCPU-CORE-REQ", pt)
        _http_post_json(
            self.base_url, "/v1/cc/llm/submit_sealed",
            {
                "lane": self.lane, "seq": seq,
                "ct_b64": base64.b64encode(ct_b).decode("ascii"),
                "tag_b64": base64.b64encode(tag_b).decode("ascii"),
            },
            api_key=self.api_key, test_client=self.test_client,
        )
        return seq

    def poll(self, max_toks: int = 64) -> list[dict]:
        self._seq_out += 1
        seq = self._seq_out
        d = _http_post_json(
            self.base_url, "/v1/cc/llm/poll_sealed",
            {"lane": self.lane, "seq": seq, "max_toks": int(max_toks)},
            api_key=self.api_key, test_client=self.test_client,
        )
        n = int(d.get("n_toks", 0))
        if n == 0:
            self._seq_out -= 1
            return []
        ct_b = base64.b64decode(d["ct_b64"])
        tag_b = base64.b64decode(d["tag_b64"])
        raw = _open(self._k_g2c, 1, seq, b"GCPU-CORE-TOK", ct_b, tag_b)
        out = []
        for i in range(n):
            tseq, rid, idx, tok, fl, _ = struct.unpack_from("<QQIIII", raw, i * 32)
            out.append({"seq": tseq, "req_id": rid, "index": idx, "token": tok, "flags": fl})
        return out
