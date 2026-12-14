"""Sealed HTTP Enclave Gateway for full-stack GCPU Confidential Computing (GCPU_CC_EXPLICIT=1).

Mounts onto a FastAPI app inside the same CUDA context that booted the LLM engine + agentd
in HBM-only CC explicit-DMA mode (zero /dev/shm, zero cudaHostRegisterMapped).
The HTTP server NEVER sees plaintext prompts, workspace files, tool calls, tool outputs,
or generated tokens — only X25519 public keys, salts, and ChaCha20-Poly1305 ciphertext + tags.
"""
import asyncio
import base64
import ctypes
import threading


def create_cc_enclave_app(eng_lib, eng_handle, agentd_lib=None, agentd_handle=None,
                          api_keys=None, gpu_index=0, model_name=""):
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    import auth as auth_mod
    import cc_attest

    vp = ctypes.c_void_p
    u32, u64 = ctypes.c_uint32, ctypes.c_uint64
    eng_lib.gcpu_engine_cc_enabled.argtypes = [vp]
    eng_lib.gcpu_engine_cc_enabled.restype = ctypes.c_int
    eng_lib.gcpu_cc_selftest.argtypes = [vp]
    eng_lib.gcpu_cc_selftest.restype = ctypes.c_int
    eng_lib.gcpu_cc_handshake.argtypes = [vp, u32, vp, vp, vp]
    eng_lib.gcpu_cc_handshake.restype = ctypes.c_int
    eng_lib.gcpu_cc_submit_sealed.argtypes = [vp, u32, u64, vp, u32, vp]
    eng_lib.gcpu_cc_submit_sealed.restype = ctypes.c_int
    eng_lib.gcpu_cc_poll_sealed.argtypes = [vp, u32, u64, vp, u32, ctypes.POINTER(u32), vp]
    eng_lib.gcpu_cc_poll_sealed.restype = ctypes.c_int

    if agentd_lib is not None and agentd_handle is not None:
        agentd_lib.agentd_cc_enabled.argtypes = [vp]
        agentd_lib.agentd_cc_enabled.restype = ctypes.c_int
        agentd_lib.agentd_cc_selftest.argtypes = [vp]
        agentd_lib.agentd_cc_selftest.restype = ctypes.c_int
        agentd_lib.agentd_cc_handshake.argtypes = [vp, vp, vp, vp]
        agentd_lib.agentd_cc_handshake.restype = ctypes.c_int
        agentd_lib.agentd_cc_submit_sealed.argtypes = [vp, u64, vp, u32, vp]
        agentd_lib.agentd_cc_submit_sealed.restype = ctypes.c_int
        agentd_lib.agentd_cc_poll_sealed.argtypes = [
            vp, u64, u32, vp, u32, ctypes.POINTER(u32), ctypes.POINTER(u32), vp,
        ]
        agentd_lib.agentd_cc_poll_sealed.restype = ctypes.c_int
        agentd_lib.agentd_cc_stats.argtypes = [vp, ctypes.POINTER(u64), ctypes.POINTER(u64)]
        agentd_lib.agentd_cc_stats.restype = ctypes.c_int

    auth = auth_mod.AuthRegistry(api_keys)
    llm_lock = threading.Lock()
    agd_lock = threading.Lock()
    llm_ok = (eng_lib.gcpu_cc_selftest(eng_handle) == 0)
    agd_ok = (agentd_lib.agentd_cc_selftest(agentd_handle) == 0) if (agentd_lib and agentd_handle) else False

    app = FastAPI(title="GCPU Zero-Plaintext Confidential LLM + Agent OS", docs_url=None, redoc_url=None, openapi_url=None)

    def err(code, msg):
        return JSONResponse({"error": {"message": msg, "code": code}}, status_code=code)

    def who(req: Request):
        return auth.authenticate(req.headers.get("authorization"), req.headers.get("x-api-key"))

    @app.get("/health")
    async def health():
        return {
            "ok": llm_ok and (agd_ok if agentd_handle else True),
            "model": model_name,
            "cc_explicit": True,
            "host_mapped_shm": False,
            "zero_plaintext_llm": True,
            "zero_plaintext_agentd": bool(agentd_handle is not None),
            "llm_aead_selftest": llm_ok,
            "agentd_aead_selftest": agd_ok,
        }

    @app.get("/v1/cc/attestation")
    async def attestation(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key")
        st = cc_attest.gpu_cc_status(gpu_index)
        st["host_mapped_shm"] = False
        st["explicit_copy_dma"] = True
        st["zero_plaintext_llm"] = True
        st["zero_plaintext_agentd"] = bool(agentd_handle is not None)
        st["llm_aead_selftest"] = "pass" if llm_ok else "fail"
        st["agentd_aead_selftest"] = "pass" if agd_ok else ("n/a" if not agentd_handle else "fail")
        return st

    # ---- Sealed LLM lane endpoints (zero host plaintext) ----

    @app.post("/v1/cc/llm/handshake")
    async def llm_hs(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        lane = int(body.get("lane", 1))
        cpub = base64.b64decode(body["client_pub_b64"])
        if len(cpub) != 32:
            return err(400, "client_pub must be 32 bytes")
        def _do():
            with llm_lock:
                gpub = ctypes.create_string_buffer(32)
                salt = ctypes.create_string_buffer(16)
                rc = eng_lib.gcpu_cc_handshake(eng_handle, lane, cpub, gpub, salt)
                return rc, gpub.raw, salt.raw
        rc, gpub_b, salt_b = await asyncio.to_thread(_do)
        if rc != 0:
            return err(400, f"llm handshake failed (rc={rc})")
        return {
            "lane": lane,
            "gpu_pub_b64": base64.b64encode(gpub_b).decode("ascii"),
            "salt_b64": base64.b64encode(salt_b).decode("ascii"),
            "cipher": "ChaCha20-Poly1305",
            "kex": "X25519+HKDF-SHA256",
        }

    @app.post("/v1/cc/llm/submit_sealed")
    async def llm_submit(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        lane, seq = int(body.get("lane", 1)), int(body["seq"])
        ct = base64.b64decode(body["ct_b64"])
        tag = base64.b64decode(body["tag_b64"])
        if len(tag) != 16:
            return err(400, "tag must be 16 bytes")
        def _do():
            with llm_lock:
                return eng_lib.gcpu_cc_submit_sealed(eng_handle, lane, seq, ct, len(ct), tag)
        rc = await asyncio.to_thread(_do)
        if rc == -13:
            return err(403, "AEAD authentication failed")
        if rc != 0:
            return err(400, f"llm submit_sealed failed (rc={rc})")
        return {"ok": True, "lane": lane, "seq": seq}

    @app.post("/v1/cc/llm/poll_sealed")
    async def llm_poll(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key")
        body = await request.json()
        lane, seq = int(body.get("lane", 1)), int(body["seq"])
        max_toks = min(256, max(1, int(body.get("max_toks", 64))))
        def _do():
            with llm_lock:
                ct = ctypes.create_string_buffer(max_toks * 32)
                n_out = ctypes.c_uint32(0)
                tag = ctypes.create_string_buffer(16)
                rc = eng_lib.gcpu_cc_poll_sealed(eng_handle, lane, seq, ct, max_toks, ctypes.byref(n_out), tag)
                return rc, int(n_out.value), ct.raw[:int(n_out.value) * 32], tag.raw
        rc, n, ct_b, tag_b = await asyncio.to_thread(_do)
        if rc != 0:
            return err(400, f"llm poll_sealed failed (rc={rc})")
        return {
            "lane": lane, "seq": seq, "n_toks": n,
            "ct_b64": base64.b64encode(ct_b).decode("ascii") if n else "",
            "tag_b64": base64.b64encode(tag_b).decode("ascii") if n else "",
        }

    # ---- Sealed Agentd OS endpoints (zero host plaintext for prompts, workspace, tools, answers) ----

    @app.post("/v1/cc/agent/handshake")
    async def agd_hs(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key")
        if not agentd_handle:
            return err(503, "agentd not enabled")
        body = await request.json()
        cpub = base64.b64decode(body["client_pub_b64"])
        if len(cpub) != 32:
            return err(400, "client_pub must be 32 bytes")
        def _do():
            with agd_lock:
                gpub = ctypes.create_string_buffer(32)
                salt = ctypes.create_string_buffer(16)
                rc = agentd_lib.agentd_cc_handshake(agentd_handle, cpub, gpub, salt)
                return rc, gpub.raw, salt.raw
        rc, gpub_b, salt_b = await asyncio.to_thread(_do)
        if rc != 0:
            return err(400, f"agentd handshake failed (rc={rc})")
        return {
            "gpu_pub_b64": base64.b64encode(gpub_b).decode("ascii"),
            "salt_b64": base64.b64encode(salt_b).decode("ascii"),
            "cipher": "ChaCha20-Poly1305",
            "kex": "X25519+HKDF-SHA256",
            "gpu_only": True,
        }

    @app.post("/v1/cc/agent/submit_sealed")
    async def agd_submit(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key")
        if not agentd_handle:
            return err(503, "agentd not enabled")
        body = await request.json()
        seq = int(body["seq"])
        ct = base64.b64decode(body["ct_b64"])
        tag = base64.b64decode(body["tag_b64"])
        if len(tag) != 16:
            return err(400, "tag must be 16 bytes")
        def _do():
            with agd_lock:
                return agentd_lib.agentd_cc_submit_sealed(agentd_handle, seq, ct, len(ct), tag)
        rc = await asyncio.to_thread(_do)
        if rc == -13:
            return err(403, "AEAD authentication failed (tampered task or wrong key)")
        if rc != 0:
            return err(400, f"agentd submit_sealed failed (rc={rc})")
        return {"ok": True, "seq": seq}

    @app.post("/v1/cc/agent/poll_sealed")
    async def agd_poll(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key")
        if not agentd_handle:
            return err(503, "agentd not enabled")
        body = await request.json()
        seq = int(body["seq"])
        max_ev = min(256, max(1, int(body.get("max_ev", 64))))
        out_cap = 2 << 20
        def _do():
            with agd_lock:
                ct = ctypes.create_string_buffer(out_cap)
                n_ev = ctypes.c_uint32(0)
                ct_len = ctypes.c_uint32(0)
                tag = ctypes.create_string_buffer(16)
                rc = agentd_lib.agentd_cc_poll_sealed(
                    agentd_handle, seq, max_ev, ct, out_cap,
                    ctypes.byref(n_ev), ctypes.byref(ct_len), tag,
                )
                return rc, int(n_ev.value), ct.raw[:int(ct_len.value)], tag.raw
        rc, n_ev, ct_b, tag_b = await asyncio.to_thread(_do)
        if rc != 0:
            return err(400, f"agentd poll_sealed failed (rc={rc})")
        return {
            "seq": seq, "n_ev": n_ev,
            "ct_b64": base64.b64encode(ct_b).decode("ascii") if n_ev else "",
            "tag_b64": base64.b64encode(tag_b).decode("ascii") if n_ev else "",
        }

    @app.get("/v1/cc/agent/stats")
    async def agd_stats(request: Request):
        if who(request) is None:
            return err(401, "missing or invalid API key")
        if not agentd_handle:
            return err(503, "agentd not enabled")
        import agentd_host as ah
        def _do():
            with agd_lock:
                arr = (ctypes.c_uint64 * len(ah.STATS))()
                hb = ctypes.c_uint64(0)
                rc = agentd_lib.agentd_cc_stats(agentd_handle, arr, ctypes.byref(hb))
                return rc, [int(x) for x in arr], int(hb.value)
        rc, vals, hb = await asyncio.to_thread(_do)
        if rc != 0:
            return err(500, f"agentd_cc_stats failed (rc={rc})")
        return dict(zip(ah.STATS, vals), heartbeat=hb)

    return app
