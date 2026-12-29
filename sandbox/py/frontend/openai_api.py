"""OpenAI-compatible chat completions on a GCPU engine lane.

Host work per request (honest accounting): the chat template and tokenization of the prompt, incremental
detokenization of the output, parsing Qwen3-Coder XML tool calls, and HTTP/JSON. The engine itself (scheduling,
model steps, sampling) runs on the GPU; this process only writes request records into its lane and reads token
records back.

One lane (gcpu_core.abi.Client) serves every API request; a poll thread routes token records by request id.
"""
import collections
import itertools
import json
import math
import re
import secrets
import threading
import time
import uuid

from gcpu_core import abi

API_ID_BIT = 1 << 62            # API request ids: bit 62 set (agentd task ids stay below 2^55, subagents use bit 63)


class LoopSink:
    """A request's callback that puts its token records into an asyncio queue. The lane's poll thread delivers the
    records of all requests of one event loop with one call_soon_threadsafe per poll (each such call writes to the
    loop's wake-up pipe: once per request and engine step was most of the front end's CPU time at 64+ streams)."""
    __slots__ = ("loop", "put")

    def __init__(self, loop, q):
        self.loop, self.put = loop, q.put_nowait

    def __call__(self, recs):                        # direct calls (errors: recs is None)
        self.loop.call_soon_threadsafe(self.put, recs)


def _merge(events):
    """Consecutive text deltas of the same kind -> one (a batch of tokens becomes one chunk per kind)."""
    out = []
    for ev in events:
        if out and ev[0] == out[-1][0] and ev[1] == out[-1][1] and isinstance(ev[2], str) and isinstance(out[-1][2], str):
            out[-1] = (ev[0], ev[1], out[-1][2] + ev[2])
        else:
            out.append(ev)
    return out


def _deliver(items):
    for put, recs in items:
        put(recs)


class EngineLane:
    """One engine lane shared by all API requests. submit() registers a callback that receives lists of
    (index, token, flags) records; a poll thread delivers them in order."""

    def __init__(self, shm, wait_s=60, interval_s=0.0, client=None):
        """interval_s > 0: a request's tokens are delivered at most every interval_s seconds (its first and last at
        once), so a stream gets fewer, larger chunks: less host CPU per token (fewer event-loop turns and socket
        writes) for coarser streaming. client: a stand-in for the shared-memory client (tests)."""
        self.c = client if client is not None else abi.Client(shm, wait_s=wait_s)
        self.geom = self.c.geom
        self.interval = max(0.0, float(interval_s))
        self._held, self._started, self._t_flush = {}, set(), 0.0   # interval: undelivered records per request
        self._subs = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = False
        self._ids = itertools.count(1)
        self._base = API_ID_BIT | (secrets.randbits(24) << 32)
        self.error = None
        self.th = threading.Thread(target=self._run, name="engine-lane", daemon=True)
        self.th.start()

    def new_id(self):
        return self._base | next(self._ids)

    def submit(self, rid, ids, max_new, cb, eos, temperature=0.0, seed=0, ckpt=0, top_k=0, top_p=1.0, park=False):
        with self._lock:
            self._subs[rid] = cb
        self.c.submit(rid, ids, max_new, temperature=temperature, seed=seed, eos=eos, ckpt=ckpt,
                      top_k=top_k, top_p=top_p, park=park)
        self._wake.set()

    def resume(self, rid, ids, max_new, cb, eos, temperature=0.0, seed=0, top_k=0, top_p=1.0, park=True):
        """The next turn of a parked request: only the new tokens."""
        with self._lock:
            self._subs[rid] = cb
        self.c.resume(rid, ids, max_new, temperature=temperature, seed=seed, eos=eos, top_k=top_k, top_p=top_p, park=park)
        self._wake.set()

    def cancel(self, rid):
        """Cancel any engine request by id (also agentd's: its CANCELLED answer goes to agentd's lane)."""
        self.c.cancel(rid)

    def forget(self, rid):
        with self._lock:
            self._subs.pop(rid, None)
            self._held.pop(rid, None)
            self._started.discard(rid)

    def active(self):
        return len(self._subs)

    def _run(self):
        idle, gap, last = 0, 0.0, 0.0                # gap: usual time between two batches of tokens
        while not self._stop:
            try:
                recs = self.c.poll()
            except Exception as ex:  # noqa: BLE001 - a corrupt ring is fatal for this lane: fail every request
                self.error = repr(ex)
                with self._lock:
                    subs, self._subs = self._subs, {}
                for cb in subs.values():
                    cb(None)
                return
            if recs:
                now = time.monotonic()
                if last and now - last < 0.1:
                    gap += 0.2 * (now - last - gap)
                idle, last = 0, now
                by = {}
                for rid, idx, tok, fl in recs:
                    by.setdefault(rid, []).append((idx, tok, fl))
                self._route(by, now)
                time.sleep(min(0.6 * gap, 0.01))     # nothing arrives before that: do not spin
                continue
            if self._held and time.monotonic() - self._t_flush >= self.interval:
                self._route({}, time.monotonic())   # held records whose interval has passed
            if not self._subs:                       # nothing outstanding: sleep until a submit
                self._wake.wait(0.2)
                self._wake.clear()
                continue
            idle += 1
            time.sleep(0.0005 if idle < 100 else 0.002)

    def _route(self, by, now):
        """Deliver this poll's records {rid: [(index, token, flags)]}: everything at once (interval 0), or held until
        the interval since the last delivery has passed (a request's first and final records go at once)."""
        flush_all = self.interval <= 0.0 or now - self._t_flush >= self.interval
        out = []
        with self._lock:
            for rid, lst in by.items():
                cb = self._subs.get(rid)
                if cb is None:
                    continue
                final = lst[-1][2] & abi.TOK_FINAL
                if final:
                    del self._subs[rid]
                held = self._held.pop(rid, None)
                if held is not None:
                    lst = held[1] + lst
                if flush_all or final or rid not in self._started:
                    out.append((cb, lst))
                    if final:
                        self._started.discard(rid)
                    else:
                        self._started.add(rid)
                else:
                    self._held[rid] = (cb, lst)
            if flush_all:
                out += self._held.values()
                self._held = {}
                self._t_flush = now
        loops = {}                                   # LoopSink callbacks: one wake-up per event loop and delivery
        for cb, lst in out:
            if isinstance(cb, LoopSink):
                loops.setdefault(cb.loop, []).append((cb.put, lst))
            else:
                cb(lst)
        for loop, items in loops.items():
            try:
                loop.call_soon_threadsafe(_deliver, items)
            except RuntimeError:                     # that event loop is closed: nobody is waiting
                pass

    def fail(self, why):
        """The engine is gone: end every open request with an error, and refuse new ones."""
        self.error = why
        self._stop = True
        self._wake.set()
        with self._lock:
            subs, self._subs = self._subs, {}
        for cb in subs.values():
            cb(None)

    def close(self, stop_engine=False):
        self._stop = True
        self._wake.set()
        self.th.join(timeout=2)
        if stop_engine:
            self.c.stop_engine()
        self.c.close()


class Detok:
    """Incremental detokenizer (prefix/read offsets) with an explicit flush."""

    def __init__(self, tok):
        self.tok, self.ids, self.p, self.r = tok, [], 0, 0

    def push(self, t):
        self.ids.append(t)
        prefix = self.tok.decode(self.ids[self.p:self.r], skip_special_tokens=True)
        full = self.tok.decode(self.ids[self.p:], skip_special_tokens=True)
        if len(full) > len(prefix) and not full.endswith("�"):
            self.p, self.r = self.r, len(self.ids)
            return full[len(prefix):]
        return ""

    def flush(self):
        prefix = self.tok.decode(self.ids[self.p:self.r], skip_special_tokens=True)
        full = self.tok.decode(self.ids[self.p:], skip_special_tokens=True)
        self.p = self.r = len(self.ids)
        return full[len(prefix):] if len(full) > len(prefix) else ""


FUNC_RE = re.compile(r"<function=(.*?)>(.*)", re.S)
PARAM_RE = re.compile(r"(?:^|\n)<parameter=(.*?)>", re.S)


def _params(body):
    """<parameter=K>\\nVALUE\\n</parameter> ... -> [(K, VALUE)]. A value runs to the last </parameter> before the next
    parameter, so it may itself contain </parameter> or </function> (a file that holds tool-call markup)."""
    starts = list(PARAM_RE.finditer(body))
    out = []
    for n, m in enumerate(starts):
        seg = body[m.end():starts[n + 1].start() if n + 1 < len(starts) else len(body)]
        end = seg.rfind("</parameter>")
        if end < 0:
            continue                                  # unterminated (cut off): dropped
        val = seg[:end]
        if val.startswith("\r\n"):
            val = val[2:]
        elif val.startswith("\n"):
            val = val[1:]
        if val.endswith("\r\n"):
            val = val[:-2]
        elif val.endswith("\n"):
            val = val[:-1]
        out.append((m.group(1).strip(), val))
    return out


def _convert(val, schema):
    """A parameter value (text) -> JSON value, by the tool schema's declared type (as vLLM's qwen3coder parser)."""
    t = (schema or {}).get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    if t is None or t == "string":
        return val
    s = val.strip()
    if s.lower() == "null":
        return None
    try:
        if t == "integer":
            return int(s)
        if t == "number":
            v = float(s)
            if not math.isfinite(v):
                return val
            return int(v) if v.is_integer() and "." not in s and "e" not in s.lower() else v
        if t == "boolean":
            if s.lower() in ("true", "false"):
                return s.lower() == "true"
            return val
        return json.loads(s)                      # object / array / anything else typed
    except (ValueError, TypeError):
        return val


def parse_tool_call(text, tools_by_name):
    """Body of one <tool_call>...</tool_call> (decoded) -> [{"name", "arguments": dict}] (empty if malformed).
    Two formats: <function=NAME><parameter=...> (Qwen3-Coder, Qwen3.5, Qwen4) and {"name", "arguments"} (Qwen2.5, Qwen3)."""
    out = []
    if text.lstrip().startswith("{"):
        try:
            c = json.loads(text)
            args = c.get("arguments", {})
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            return out
        ok = isinstance(c.get("name"), str) and c["name"] and isinstance(args, dict)
        return [dict(name=c["name"], arguments=args)] if ok else out
    m = FUNC_RE.search(text)                          # one function per <tool_call> (Qwen3-Coder format)
    if m is None:
        return out
    name, body = m.group(1).strip(), m.group(2)
    end = body.rfind("</function>")
    if end >= 0:
        body = body[:end]
    props = (((tools_by_name.get(name) or {}).get("parameters") or {}).get("properties") or {})
    args = {k: _convert(v, props.get(k)) for k, v in _params(body)}
    out.append(dict(name=name, arguments=args))
    return out


class OutputParser:
    """Token ids of one completion -> reasoning / content / tool-call deltas. Tool calls are delimited by the
    special ids <tool_call>/</tool_call> (text cannot forge them). ct: the model's ChatTokens."""

    def __init__(self, tok, ct, thinking, tools):
        self.tok, self.ct = tok, ct
        self.mode = "think" if thinking else "content"
        self.det = Detok(tok)
        self.tools = {}
        for t in tools or []:
            f = t.get("function", t) if isinstance(t, dict) else {}
            if f.get("name"):
                self.tools[f["name"]] = f
        self.reasoning, self.content, self.tool_calls = "", "", []
        self.buf = []
        self.n = 0
        self.h = getattr(ct, "harmony", None)            # harmony channels instead of <think> / <tool_call>
        self.hstate, self.hbuf, self.htool = "between", [], None

    def _flush(self):
        s = self.det.flush()
        self.det = Detok(self.tok)
        return s

    def _text(self, s, out):
        if not s:
            return
        if self.mode == "think":
            self.reasoning += s
            out.append(("reasoning", s))
        else:
            if self.tool_calls and not s.strip():
                return                                  # whitespace between / after tool calls
            self.content += s
            out.append(("content", s))

    def _hclose(self, out):
        """End of a harmony message: flush its text, or turn a function call's body into a tool call."""
        if self.hstate == "tool":
            body = self.tok.decode(self.buf, skip_special_tokens=True).strip()
            try:
                args = json.loads(body) if body else {}
            except ValueError:
                args = None
            if isinstance(args, dict) and self.tools:
                c = dict(name=self.htool, arguments=args, id="call_" + uuid.uuid4().hex[:24])
                self.tool_calls.append(c)
                out.append(("tool_call", c))
            else:                                       # no tools asked for, or not JSON: keep it visible as text
                self.mode = "content"
                self._text(body, out)
            self.buf = []
        elif self.hstate == "msg":
            self._text(self._flush(), out)
        self.hstate = "between"

    def _harmony(self, t):
        out, h = [], self.h
        if t == h["channel"] or t == h["start"]:
            self._hclose(out)
            self.hstate, self.hbuf = ("channel" if t == h["channel"] else "role"), []
        elif t == h["message"]:
            head = self.tok.decode(self.hbuf, skip_special_tokens=False).strip()
            m = re.search(r"to=functions\.([\w.\-]+)", head)
            if m:                                       # commentary to=functions.NAME <|constrain|>json
                self.hstate, self.htool, self.buf = "tool", m.group(1), []
            else:
                self.hstate = "msg"
                self.mode = "think" if head.split()[:1] == ["analysis"] else "content"
        elif t in (h["end"], h["call"], h["ret"]) or t in self.ct.eos:
            self._hclose(out)
        elif self.hstate in ("channel", "role"):
            self.hbuf.append(t)
        elif self.hstate == "tool":
            self.buf.append(t)
        else:
            if self.hstate == "between":                # text outside any message: show it as content
                self.hstate, self.mode = "msg", "content"
            self._text(self.det.push(t), out)
        return out

    def push(self, t):
        out = []
        self.n += 1
        if self.h:
            return self._harmony(t)
        if t in self.ct.eos:
            return out
        if self.mode == "tool":
            if t == self.ct.tool_end:
                body = self.tok.decode(self.buf, skip_special_tokens=False)
                calls = parse_tool_call(body, self.tools)
                if calls:
                    for c in calls:
                        c["id"] = "call_" + uuid.uuid4().hex[:24]
                        self.tool_calls.append(c)
                        out.append(("tool_call", c))
                else:                                   # malformed: keep it visible as text
                    self.mode = "content"
                    self._text("<tool_call>" + body + "</tool_call>", out)
                self.mode, self.buf = "content", []
            else:
                self.buf.append(t)
            return out
        if t == self.ct.think_end and self.mode == "think":
            self._text(self._flush(), out)
            self.mode = "content"
            return out
        if t == self.ct.think and self.mode == "content" and not self.content.strip():
            self._text(self._flush(), out)
            self.mode = "think"
            return out
        if t == self.ct.tool and self.ct.tools and self.tools:
            self._text(self._flush(), out)
            self.mode, self.buf = "tool", []
            return out
        self._text(self.det.push(t), out)
        return out

    def finish(self):
        out = []
        if self.h:
            self._hclose(out)
            return out
        if self.mode == "tool":                         # cut off inside a call (max_tokens): keep as text
            body = self.tok.decode(self.buf, skip_special_tokens=False)
            self.mode = "content"
            self._text("<tool_call>" + body, out)
        else:
            self._text(self._flush(), out)
        return out


class RawParser:
    """Text completions: token ids -> text only (no reasoning or tool-call parsing); end-of-turn ids are not text."""

    def __init__(self, tok, ct):
        self.det, self.ct = Detok(tok), ct
        self.reasoning, self.content, self.tool_calls = "", "", []

    def push(self, t):
        if t in self.ct.eos:
            return []
        s = self.det.push(t)
        self.content += s
        return [("content", s)] if s else []

    def finish(self):
        s = self.det.flush()
        self.content += s
        return [("content", s)] if s else []


class BadRequest(Exception):
    def __init__(self, msg, code=400, etype="invalid_request_error"):
        super().__init__(msg)
        self.code, self.etype = code, etype


def _int(v, name):
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, str):
        try:
            v = int(v.strip())
        except ValueError:
            pass
    if not isinstance(v, int) or isinstance(v, bool):
        raise BadRequest("%s must be an integer" % name)
    return v


def _float(v, name):
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            pass
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
        raise BadRequest("%s must be a finite number" % name)
    return float(v)


MAX_STOP = 8
MAX_N = 16                      # choices per request (n)


def _args_dict(a):
    if a is None or a == "":
        return {}
    if isinstance(a, dict):
        return a
    if isinstance(a, str):
        try:
            v = json.loads(a)
        except ValueError:
            raise BadRequest("tool_calls[].function.arguments is not valid JSON: %r" % a[:200])
        if isinstance(v, dict):
            return v
        raise BadRequest("tool_calls[].function.arguments must be a JSON object")
    raise BadRequest("tool_calls[].function.arguments must be a JSON object string")


def _content(c):
    if c is None or isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for p in c:
            if isinstance(p, str):
                parts.append({"type": "text", "text": p})
            elif isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                parts.append({"type": "text", "text": p.get("text", "")})
            elif isinstance(p, dict) and p.get("type") in ("image_url", "image", "input_image", "video", "audio"):
                raise BadRequest("this GCPU server serves text only (content part %r)" % p.get("type"))
            else:
                raise BadRequest("unsupported content part %r" % (p.get("type") if isinstance(p, dict) else p))
        return "".join(p["text"] for p in parts)
    return json.dumps(c)


def template_messages(msgs):
    """OpenAI messages -> the chat template's message dicts (arguments as dicts, text-only content)."""
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest("messages must be a non-empty list")
    out = []
    for m in msgs:
        if not isinstance(m, dict) or "role" not in m:
            raise BadRequest("each message needs a role")
        role = m["role"]
        if role == "function":
            role = "tool"
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise BadRequest("unsupported role %r" % role)
        d = {"role": role, "content": _content(m.get("content"))}
        if role == "assistant":
            tcs = []
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or {}
                tcs.append({"id": tc.get("id"), "type": "function",
                            "function": {"name": f.get("name", ""), "arguments": _args_dict(f.get("arguments"))}})
            if tcs:
                d["tool_calls"] = tcs
            r = m.get("reasoning_content", m.get("reasoning"))
            if r:
                d["reasoning_content"] = r
            if d["content"] is None:
                d["content"] = ""
        elif role == "tool":
            d["tool_call_id"] = m.get("tool_call_id") or m.get("name")
            if d["content"] is None:
                d["content"] = ""
        out.append(d)
    return out


EFFORT = {"none": "off", "minimal": "off", "off": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"}


REJECT_WHY = {abi.REJECT_BAD_RECORD: "bad record", abi.REJECT_TOO_LONG: "too long", abi.REJECT_NO_CAPACITY: "no KV capacity",
              abi.REJECT_NOT_PARKED: "not parked", abi.REJECT_DUPLICATE: "duplicate id",
              abi.REJECT_LANE_CLOSED: "the server's engine lane was closed"}


class ConvCache:
    """The previous answer. A chat request that ends normally stays parked in the engine (its KV and, for a hybrid
    model, its recurrent state after the last token), keyed by all of its tokens: prompt + answer. A later request of
    the same tenant whose prompt starts with them resumes it with only the new tokens, so neither the history nor the
    answer is computed again. (The prompt cache's checkpoints only reach the end of an earlier prompt, and a client may
    change the end of a prompt.) At most `cap` are kept; the least recently used is cancelled to make room. Parked
    requests hold engine slots of their own (gcpu_serve --api-parked)."""

    def __init__(self, lane, cap):
        self.lane, self.cap = lane, cap
        self._lock = threading.Lock()
        self._e = collections.OrderedDict()            # rid -> (scope, tokens)
        self.stats = dict(resumed=0, resumed_tokens=0, parked=0, dropped=0)

    def claim(self, scope, ids):
        """(rid, n): the parked request whose n tokens are the longest proper prefix of ids, taken out; or None."""
        with self._lock:
            best = None
            for rid, (sc, toks) in self._e.items():
                n = len(toks)
                if (sc == scope and n < len(ids) and (best is None or n > best[1]) and ids[n - 1] == toks[-1]
                        and ids[:n] == toks):
                    best = (rid, n)
            if best:
                del self._e[best[0]]
                self.stats["resumed"] += 1; self.stats["resumed_tokens"] += best[1]
            return best

    def put(self, rid, scope, toks):
        drop = []
        with self._lock:
            self._e[rid] = (scope, toks)
            self.stats["parked"] += 1
            while len(self._e) > self.cap:
                drop.append(self._e.popitem(last=False)[0])
                self.stats["dropped"] += 1
        for r in drop:
            self.lane.cancel(r)

    def clear(self):
        with self._lock:
            rids, self._e = list(self._e), collections.OrderedDict()
        for r in rids:
            self.lane.cancel(r)


class ChatService:
    def __init__(self, lane, tok_enc, tok_dec, ct, enc_lock, model_name, max_model_len, slots, default_thinking=False,
                 default_max_tokens=8192, default_temperature=0.0, parked=0, default_top_k=0, default_top_p=1.0):
        self.lane, self.tok_enc, self.tok_dec, self.ct, self.enc_lock = lane, tok_enc, tok_dec, ct, enc_lock
        self._pre = {}                     # (system messages, tools) -> their rendered prefix ids (prompt cache)
        self.model_name, self.max_model_len = model_name, max_model_len
        self.default_thinking, self.default_max_tokens = default_thinking, default_max_tokens
        self.default_temperature = default_temperature
        self.default_top_k, self.default_top_p = default_top_k, default_top_p   # for requests that set none
        self.slots = slots                   # asyncio.Semaphore: never more API requests in the engine than API slots
        self.conv = ConvCache(lane, parked) if parked > 0 else None   # the previous answer (see ConvCache)
        self.stats = dict(requests=0, prompt_tokens=0, completion_tokens=0, errors=0)

    # -- request -> prompt ids (runs in a worker thread: template + tokenizer are host CPU work)
    def prepare(self, body, scope=None):
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        n = 1 if body.get("n") is None else _int(body["n"], "n")
        if not 1 <= n <= MAX_N:
            raise BadRequest("n must be in [1, %d]" % MAX_N)
        msgs = template_messages(body.get("messages"))
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":
            tools = None
        if tools is not None and not isinstance(tools, list):
            raise BadRequest("tools must be a list")
        if tools and not self.ct.tools:
            raise BadRequest("tool calls are not supported for this model: its tokenizer has no <tool_call> tokens")
        kw = body.get("chat_template_kwargs") or {}
        if not isinstance(kw, dict):
            raise BadRequest("chat_template_kwargs must be an object")
        kw = dict(kw)
        effort = kw.pop("reasoning_effort", None) or body.get("reasoning_effort")
        think = kw.pop("enable_thinking", None)
        if effort is not None:
            effort = EFFORT.get(str(effort).lower())
            if effort is None:
                raise BadRequest("reasoning_effort must be one of none, low, medium, high, xhigh")
        if think is None:
            think = (effort != "off") if effort is not None else self.default_thinking
        if not think:
            effort = None
        tkw = dict(enable_thinking=bool(think))
        if effort and effort != "off":
            tkw["reasoning_effort"] = effort
        try:
            with self.enc_lock:
                self.tok_enc.segment_scope = scope          # the tokenizer's segment cache is per tenant
                ids = self.tok_enc.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True, **tkw)
        except BadRequest:
            raise
        except Exception as ex:  # noqa: BLE001 - template errors are the client's
            raise BadRequest("chat template: %s" % ex)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        ids = list(ids)
        ckpt = self._prefix_len(msgs, tools, tkw, ids, scope)
        return dict(self._limits(body, ids, "messages", self.default_max_tokens), ids=ids, ckpt=ckpt,
                    thinking=self.ct.opens_thinking(ids), tools=tools or [], n=n)

    def _limits(self, body, ids, what, default_max):
        """Output length, stop strings, sampling and stream options (chat and text completions alike)."""
        room = self.max_model_len - len(ids)
        if room < 1 or len(ids) > self.lane.geom["max_prompt"]:
            raise BadRequest("This model's maximum context length is %d tokens; the %s have %d tokens."
                             % (self.max_model_len, what, len(ids)))
        mx = body.get("max_completion_tokens")
        if mx is None:                                # a client may send the unused one as null
            mx = body.get("max_tokens")
        mx = default_max if mx is None else _int(mx, "max_tokens")
        if mx < 1:
            raise BadRequest("max_tokens must be >= 1")
        stop = body.get("stop")
        stop = [stop] if isinstance(stop, str) else (stop if stop is not None else [])
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise BadRequest("stop must be a string or a list of strings")
        stop = [x for x in stop if x]                 # an empty string would end every reply at once
        if len(stop) > MAX_STOP:
            raise BadRequest("at most %d stop sequences" % MAX_STOP)
        temp = body.get("temperature")
        temp = self.default_temperature if temp is None else _float(temp, "temperature")
        if not 0.0 <= temp <= 100.0:                  # the engine's range
            raise BadRequest("temperature must be in [0, 100]")
        top_p = body.get("top_p")
        top_p = self.default_top_p if top_p is None else _float(top_p, "top_p")
        if not (0.0 < top_p <= 1.0):
            raise BadRequest("top_p must be in (0, 1]")
        top_k = body.get("top_k")
        top_k = self.default_top_k if top_k is None else _int(top_k, "top_k")
        if top_k == -1:                               # vLLM's "no top-k"
            top_k = 0
        if not 0 <= top_k <= abi.TOP_K_MAX:
            raise BadRequest("top_k must be in [0, %d] (-1 or 0: no top-k)" % abi.TOP_K_MAX)
        seed = body.get("seed")
        seed = secrets.randbits(31) if seed is None else _int(seed, "seed") & 0x7FFFFFFF
        so = body.get("stream_options") or {}
        if not isinstance(so, dict):
            raise BadRequest("stream_options must be an object")
        ignore_eos = body.get("ignore_eos")             # vLLM's extension: generate max_tokens whatever the model ends with
        if ignore_eos is not None and not isinstance(ignore_eos, bool):
            raise BadRequest("ignore_eos must be a boolean")
        return dict(max_new=min(mx, room), stop=stop, temperature=temp, top_k=top_k, top_p=top_p, seed=seed,
                    ignore_eos=bool(ignore_eos), stream=bool(body.get("stream")), include_usage=bool(so.get("include_usage")))

    # -- text completions (/v1/completions): a prompt (text or token ids) -> text, no chat template
    def prepare_completion(self, body, scope=None):
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        n = 1 if body.get("n") is None else _int(body["n"], "n")
        if not 1 <= n <= MAX_N:
            raise BadRequest("n must be in [1, %d]" % MAX_N)
        if body.get("best_of") not in (None, 1):
            raise BadRequest("only best_of=1 is supported")
        if body.get("logprobs") not in (None, 0, False):
            raise BadRequest("logprobs are not supported yet")
        if body.get("suffix") is not None:
            raise BadRequest("suffix is not supported")
        prompt = body.get("prompt")
        if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], (str, list)):
            prompt = prompt[0]                        # a batch of one
        try:
            vocab = len(self.tok_dec)
        except TypeError:                             # a tokenizer without a size: ids are only checked to be >= 0
            vocab = 1 << 31
        if isinstance(prompt, str):
            if not prompt:
                raise BadRequest("prompt is empty")
            bt = getattr(self.tok_dec, "backend_tokenizer", None)
            with self.enc_lock:                       # the Rust tokenizer: no shared settings are changed
                ids = list(bt.encode(prompt, add_special_tokens=True).ids if bt is not None else self.tok_dec.encode(prompt))
            echo = prompt
        elif isinstance(prompt, list) and prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt):
            if not all(0 <= t < vocab for t in prompt):
                raise BadRequest("prompt token ids must be in [0, %d)" % vocab)
            ids = list(prompt)
            echo = None
        else:
            raise BadRequest("prompt must be a string or a list of token ids (batches of more than one are not supported)")
        if not ids:
            raise BadRequest("prompt is empty")
        p = dict(self._limits(body, ids, "prompt", 16), ids=ids, ckpt=0, thinking=False, tools=[], raw=True, n=n)
        if body.get("echo"):
            p["echo"] = echo if echo is not None else self.tok_dec.decode(ids)
        return p

    def _prefix_len(self, msgs, tools, tkw, ids, scope=None):
        """Length of the prompt's leading system messages + tools as the template renders them: the prefix other
        requests with the same instructions and tools share. The engine's prompt cache checkpoints it (hybrid
        models), so those requests skip its prefill. 0 if the prompt does not start with it."""
        lead = []
        for m in msgs:
            if m.get("role") not in ("system", "developer"):
                break
            lead.append(m)
        if not lead and not tools:
            return 0
        key = json.dumps([lead, tools, sorted(tkw.items())], sort_keys=True, default=str)
        pre = self._pre.get(key)
        if pre is None:
            try:
                with self.enc_lock:
                    self.tok_enc.segment_scope = scope
                    pre = self.tok_enc.apply_chat_template(lead, tools=tools, tokenize=True, add_generation_prompt=False, **tkw)
                pre = list(pre["input_ids"] if hasattr(pre, "keys") else pre)
            except Exception:  # noqa: BLE001 - e.g. a template that needs a user turn: no checkpoint
                pre = []
            if len(self._pre) > 256:
                self._pre.clear()
            self._pre[key] = pre
        return len(pre) if pre and ids[:len(pre)] == pre else 0

    # -- the generation: an async generator of ("delta", kind, value) and a final ("end", finish, usage)
    async def generate(self, p, loop):
        import asyncio
        q = asyncio.Queue()
        rid = self.lane.new_id()
        parser = RawParser(self.tok_dec, self.ct) if p.get("raw") else OutputParser(self.tok_dec, self.ct, p["thinking"], p["tools"])
        stops = p["stop"]
        hold = max((len(s) for s in stops), default=1) - 1
        sent = 0                               # content chars already released (stop-string hold-back)
        n_tok, finish, t_first = 0, None, None
        gen = []                               # the answer's tokens, as the engine has them (the conversation cache)
        eos = [] if p.get("ignore_eos") else self.ct.eos
        cb = LoopSink(loop, q)
        scope = p.get("scope")

        def fresh():
            self.lane.submit(rid, p["ids"], p["max_new"], cb, eos, temperature=p["temperature"], seed=p["seed"],
                             ckpt=p.get("ckpt", 0), top_k=p.get("top_k", 0), top_p=p.get("top_p", 1.0),
                             park=self.conv is not None and not p.get("no_park"))
        async with self.slots:
            if self.lane.error:
                raise BadRequest("the engine stopped: %s" % self.lane.error, 503, "server_error")
            conv = self.conv if not p.get("no_park") else None   # n > 1: no choice is parked or resumed
            hit = conv.claim(scope, p["ids"]) if conv is not None else None
            resumed = hit is not None
            if resumed:
                rid = hit[0]
                self.lane.resume(rid, p["ids"][hit[1]:], p["max_new"], cb, eos, temperature=p["temperature"],
                                 seed=p["seed"], top_k=p.get("top_k", 0), top_p=p.get("top_p", 1.0))
            else:
                fresh()
            self.stats["requests"] += 1
            try:
                while finish is None:
                    recs = await q.get()
                    while recs is not None and not q.empty():   # all that is here already: one batch, fewer chunks
                        more = q.get_nowait()
                        recs = None if more is None else recs + more
                    if recs is None:
                        raise BadRequest("the engine stopped: %s" % self.lane.error, 503, "server_error")
                    pend = []                          # this batch's deltas, merged before they go out
                    for idx, tok, fl in recs:
                        if fl & abi.TOK_REJECTED and resumed and n_tok == 0:   # the parked request is gone: start over
                            self.lane.forget(rid)
                            resumed, rid = False, self.lane.new_id()
                            fresh()
                            break
                        if fl & abi.TOK_REJECTED:
                            mine = tok in (abi.REJECT_TOO_LONG, abi.REJECT_NO_CAPACITY)   # else the server built a bad record
                            raise BadRequest("the engine rejected the request (reason %d: %s)" % (tok, REJECT_WHY.get(tok, "?")),
                                             400 if mine else 500, "invalid_request_error" if mine else "server_error")
                        if fl & abi.TOK_CANCELLED:
                            finish = "cancelled"
                            break
                        n_tok += 1
                        gen.append(tok)
                        t_first = t_first or time.perf_counter()
                        # with stop strings, content goes out as "release" events (hold-back) only
                        pend += [("delta", kind, val) for kind, val in parser.push(tok) if not (stops and kind == "content")]
                        if fl & abi.TOK_FINAL:
                            finish = "length" if fl & abi.TOK_LENGTH and not fl & abi.TOK_EOS else "stop"
                            pend += [("delta", kind, val) for kind, val in parser.finish() if not (stops and kind == "content")]
                        if stops and finish != "stop_string":
                            # release content up to the hold-back; cut at a stop string
                            cut = min((i for i in (parser.content.find(s, max(0, sent - len(s))) for s in stops) if i >= 0),
                                      default=-1)
                            if cut >= 0:
                                parser.content = parser.content[:cut]
                                if cut > sent:
                                    pend.append(("release", "content", parser.content[sent:cut]))
                                sent = cut
                                finish = "stop_string"
                                self.lane.forget(rid)
                                self.lane.cancel(rid)
                                break
                            upto = len(parser.content) if finish else max(sent, len(parser.content) - hold)
                            if upto > sent:
                                pend.append(("release", "content", parser.content[sent:upto]))
                                sent = upto
                        if finish:
                            break
                    for ev in _merge(pend):
                        yield ev
            except BaseException:
                if finish is None:                     # client went away or an error: free the engine slot
                    self.lane.forget(rid)
                    self.lane.cancel(rid)
                raise
        if conv is not None:
            if finish in ("stop", "length"):           # ended normally: parked in the engine, kept for the next turn
                conv.put(rid, scope, list(p["ids"]) + gen)
            elif finish == "cancelled":
                self.lane.forget(rid)
        if finish == "stop_string":
            finish = "stop"
        if parser.tool_calls and finish == "stop":
            finish = "tool_calls"
        usage = dict(prompt_tokens=len(p["ids"]), completion_tokens=n_tok, total_tokens=len(p["ids"]) + n_tok)
        self.stats["prompt_tokens"] += len(p["ids"])
        self.stats["completion_tokens"] += n_tok
        yield ("end", finish, usage, parser)

    async def choices(self, p, loop):
        """(choice index, event) of generate() for each of the request's n choices. Choice 0 starts at once; the others
        when its first token is out, so their prompt is in the prefix cache by then (computed once, not n times).
        They sample with seeds seed + i. A choice that fails, or the client going away, ends all of them."""
        import asyncio
        n = p.get("n", 1)
        if n == 1:
            async for ev in self.generate(p, loop):
                yield 0, ev
            return
        q, first = asyncio.Queue(), asyncio.Event()

        async def run(i):
            try:
                if i:
                    await first.wait()
                async for ev in self.generate(dict(p, seed=(p["seed"] + i) & 0x7FFFFFFF, no_park=True), loop):
                    first.set()
                    q.put_nowait((i, ev))
            except asyncio.CancelledError:
                raise
            except BaseException as ex:  # noqa: BLE001 - delivered to the request
                q.put_nowait((i, ex))
            finally:
                first.set()
        tasks = [asyncio.ensure_future(run(i)) for i in range(n)]
        try:
            left = n
            while left:
                i, ev = await q.get()
                if isinstance(ev, BaseException):
                    raise ev
                yield i, ev
                left -= ev[0] == "end"
        finally:
            for t in tasks:
                t.cancel()

    @staticmethod
    def _usage(ends):
        """Usage of n choices: the prompt once, the completions summed."""
        u = dict(ends[0][2])
        u["completion_tokens"] = sum(e[2]["completion_tokens"] for e in ends)
        u["total_tokens"] = u["prompt_tokens"] + u["completion_tokens"]
        return u

    async def _ends(self, p, loop):
        ends = {}
        async for i, ev in self.choices(p, loop):
            if ev[0] == "end":
                ends[i] = ev
        return [ends[i] for i in range(len(ends))]

    async def complete(self, p, loop):
        """Non-streaming: the whole message of each choice."""
        ends, out = await self._ends(p, loop), []
        for i, (_, finish, _u, parser) in enumerate(ends):
            msg = {"role": "assistant", "content": parser.content if (parser.content.strip() or not parser.tool_calls) else None}
            if parser.reasoning:
                msg["reasoning_content"] = parser.reasoning
            if parser.tool_calls:
                msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                                     for c in parser.tool_calls]
            out.append({"index": i, "message": msg, "finish_reason": finish, "logprobs": None})
        return {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
                "model": self.model_name, "choices": out, "usage": self._usage(ends)}

    async def complete_text(self, p, loop):
        """/v1/completions, not streaming."""
        ends = await self._ends(p, loop)
        return {"id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion", "created": int(time.time()),
                "model": self.model_name, "usage": self._usage(ends),
                "choices": [{"index": i, "text": (p.get("echo") or "") + e[3].content, "logprobs": None,
                             "finish_reason": e[1]} for i, e in enumerate(ends)]}

    async def stream_text(self, p, loop):
        """/v1/completions, streaming: SSE lines (text_completion objects)."""
        cid, created = "cmpl-" + uuid.uuid4().hex, int(time.time())

        def chunk(i, text, finish=None, usage=None):
            d = {"id": cid, "object": "text_completion", "created": created, "model": self.model_name,
                 "choices": [{"index": i, "text": text, "logprobs": None, "finish_reason": finish}] if usage is None else []}
            if usage is not None:
                d["usage"] = usage
            return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"

        if p.get("echo"):
            for i in range(p.get("n", 1)):
                yield chunk(i, p["echo"])
        has_stops, ends = bool(p["stop"]), {}
        async for i, ev in self.choices(p, loop):
            if ev[0] == "end":
                ends[i] = ev
                yield chunk(i, "", ev[1])
                continue
            if ev[1] != "content" or (ev[0] == "delta" and has_stops):
                continue                               # with stop strings, text goes out through "release"
            yield chunk(i, ev[2])
        if p["include_usage"]:
            yield chunk(0, "", usage=self._usage([ends[i] for i in range(len(ends))]))
        yield "data: [DONE]\n\n"

    async def stream(self, p, loop):
        """Streaming: SSE lines (chat.completion.chunk)."""
        cid, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())

        def chunk(i, delta, finish=None, usage=None):
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": self.model_name,
                 "choices": [{"index": i, "delta": delta, "finish_reason": finish, "logprobs": None}] if usage is None else []}
            if usage is not None:
                d["usage"] = usage
            return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"

        n = p.get("n", 1)
        for i in range(n):
            yield chunk(i, {"role": "assistant", "content": ""})
        ntc, ends = [0] * n, {}
        has_stops = bool(p["stop"])
        async for i, ev in self.choices(p, loop):
            if ev[0] == "end":
                ends[i] = ev
                yield chunk(i, {}, ev[1])
                continue
            kind, val = ev[1], ev[2]
            if ev[0] == "delta" and kind == "content" and has_stops:
                continue                               # content goes out through "release" (stop-string hold-back)
            if kind == "content":
                yield chunk(i, {"content": val})
            elif kind == "reasoning":
                yield chunk(i, {"reasoning_content": val})
            elif kind == "tool_call":
                yield chunk(i, {"tool_calls": [{"index": ntc[i], "id": val["id"], "type": "function",
                                                "function": {"name": val["name"],
                                                             "arguments": json.dumps(val["arguments"], ensure_ascii=False)}}]})
                ntc[i] += 1
        if p["include_usage"]:
            yield chunk(0, {}, usage=self._usage([ends[i] for i in range(len(ends))]))
        yield "data: [DONE]\n\n"
