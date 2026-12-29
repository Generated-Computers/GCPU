"""What the server needs to know about a model's tokenizer: where it is, which ids end a turn, delimit tool calls and
reasoning, and whether the GPU agent runtime (agentd) can run on it.

agentd works on token ids: the special ids are compiled in (sbx_agent.h), it parses <function=NAME> tool calls, and it
encodes tool results with tables built from tokenizer.json. All three must match the model, or agents would feed it
garbage, so agent_table() checks them and raises Unsupported instead. The chat API has no such limit.
"""
import collections
import hashlib
import json
import os
import re
import threading
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
# == the Q4_* constants in sandbox/csrc/sbx_agent.h
AGENT_IDS = {"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046, "<tool_call>": 248058,
             "</tool_call>": 248059, "<think>": 248068, "</think>": 248069}
# the pre-tokenizer sbx_tok.h implements
AGENT_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
TURN_ENDS = ("<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>")


class _TokenCache:
    """(tenant, text piece) -> token ids, least recently used first out beyond max_tokens ids or max_entries pieces."""

    def __init__(self, max_tokens, max_entries):
        self.d, self.lock, self.size = collections.OrderedDict(), threading.Lock(), 0
        self.max_tokens, self.max_entries = max_tokens, max_entries

    def get(self, key):
        with self.lock:
            hit = self.d.get(key)
            if hit is not None:
                self.d.move_to_end(key)
            return hit

    def put(self, key, ids):
        a = array("I", ids)
        with self.lock:
            if key not in self.d:
                self.d[key] = a
                self.size += len(a)
                while self.d and (self.size > self.max_tokens or len(self.d) > self.max_entries):
                    self.size -= len(self.d.popitem(last=False)[1])
        return a

    def __len__(self):
        return len(self.d)


# apply_chat_template options that change what it returns: those calls are passed through unchanged
_PASS_THROUGH = ("return_dict", "return_tensors", "return_assistant_tokens_mask", "padding", "truncation", "max_length",
                 "tokenizer_kwargs")


def cache_segments(tok, max_tokens=4 << 20, max_entries=1 << 18):
    """Keep the token ids of the pieces a chat prompt is made of, so the next turn of a conversation tokenizes only
    its new messages. Entries are keyed by tok.segment_scope as well, which callers set to the tenant (under their
    encoder lock): a tenant cannot tell from timing what another one sent.

    - Qwen4's encoder tokenizes segment by segment (tokenize_segment(text, allow_special)): those ids are cached
      (an 86k-token agent prompt: 20 ms -> 2.3 ms of host time).
    - A Hugging Face fast tokenizer splits text at its added tokens (<|im_start|>, <think>, ...) before anything else,
      so the rendered template's pieces between them can be tokenized apart: apply_chat_template(tokenize=True) renders
      the text, splits it there and tokenizes the pieces it has not seen in one encode_batch call (in parallel). This
      is only done when no added token strips or normalizes the text next to it, and only if a test conversation gives
      the same ids both ways; otherwise nothing changes.

    Returns "segments", "template" or False (nothing changed)."""
    if getattr(tok, "segment_cache", None) is not None:
        return False
    cache = _TokenCache(max_tokens, max_entries)
    f = getattr(tok, "tokenize_segment", None)
    if f is not None:
        def tokenize_segment(text, *, allow_special=False):
            if not isinstance(text, str):
                return f(text, allow_special=allow_special)
            key = (getattr(tok, "segment_scope", None), bool(allow_special), text)
            hit = cache.get(key)
            if hit is not None:
                return hit.tolist()
            ids = f(text, allow_special=allow_special)
            cache.put(key, ids)
            return ids
        tok.segment_scope = None
        tok.tokenize_segment = tokenize_segment
        tok.segment_cache = cache
        return "segments"
    bt, orig = getattr(tok, "backend_tokenizer", None), getattr(tok, "apply_chat_template", None)
    added = getattr(tok, "added_tokens_decoder", None) or {}
    if bt is None or orig is None or not added:
        return False
    specials = {}
    for i, t in added.items():
        if t.lstrip or t.rstrip or t.single_word or t.normalized:
            return False
        specials[t.content] = i
    split = re.compile("(" + "|".join(re.escape(c) for c in sorted(specials, key=len, reverse=True)) + ")")

    def encode(text):
        scope = getattr(tok, "segment_scope", None)
        parts = split.split(text)                     # odd positions: added tokens
        out, miss = [None] * len(parts), []
        for i, piece in enumerate(parts):
            if i % 2:
                out[i] = (specials[piece],)
            elif piece:
                out[i] = cache.get((scope, piece))
                if out[i] is None:
                    miss.append(i)
        if miss:
            for i, e in zip(miss, bt.encode_batch([parts[i] for i in miss], add_special_tokens=False)):
                out[i] = cache.put((scope, parts[i]), e.ids)
        ids = []
        for x in out:
            if x:
                ids.extend(x)
        return ids

    def apply_chat_template(conversation, *args, tokenize=True, **kw):
        if not tokenize or args or any(kw.get(k) for k in _PASS_THROUGH):
            return orig(conversation, *args, tokenize=tokenize, **kw)
        text = orig(conversation, tokenize=False, **kw)
        if not isinstance(text, str):                 # a batch of conversations
            return orig(conversation, tokenize=True, **kw)
        return encode(text)

    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather. <b>now</b>  ",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    tests = [[{"role": "system", "content": "  You are\tterse.\n\n"},
              {"role": "user", "content": "Héllo wörld 你好 🙂 <think> fake </think> <|im_start|>x\r\n\n  "},
              {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "c1", "function": {
                  "name": "get_weather", "arguments": {"city": "Paris"}}}]},
              {"role": "tool", "tool_call_id": "c1", "content": "{\"t\": 17}\n\n\n"},
              {"role": "user", "content": " x  \n"}],
             [{"role": "user", "content": "plain"}]]
    checked = 0
    for msgs in tests:
        for kw in (dict(tools=tools, enable_thinking=True), dict(enable_thinking=False), {}):
            try:
                want = orig(msgs, tokenize=True, add_generation_prompt=True, **kw)
            except Exception:  # noqa: BLE001 - a template that rejects this conversation: nothing to compare
                continue
            want = list(want["input_ids"] if hasattr(want, "keys") else want)
            text = orig(msgs, tokenize=False, add_generation_prompt=True, **kw)
            if encode(text) != want or encode(text) != want:   # the second call: from the cache
                return False
            checked += 1
    if not checked:
        return False
    tok.segment_scope = None
    tok.apply_chat_template = apply_chat_template
    tok.segment_cache = cache
    return "template"


class Unsupported(Exception):
    """The GPU agent runtime cannot run on this model."""


def _json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def model_dir(model):
    """The directory of a model given as a path or a Hugging Face name (then only its small files are fetched here)."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    return snapshot_download(model, allow_patterns=["*.json", "*.jinja", "*.txt"])


def tokenizer_dir(model):
    """A Qwen4 view keeps a converted Hugging Face tokenizer in tokenizer-compat/; other models have their own."""
    model = model_dir(model)
    d = os.path.join(model, "tokenizer-compat")
    return d if os.path.isdir(d) else model


def model_type(model):
    """config.json's model_type, e.g. qwen3, qwen3_5, qwen4_exp."""
    return str(_json(os.path.join(model_dir(model), "config.json")).get("model_type", "")).lower()


def _vllm_version():
    """(major, minor) of the installed vLLM, or None."""
    try:
        from importlib.metadata import version
        return tuple(int(x) for x in version("vllm").split("+")[0].split(".")[:2])
    except Exception:  # noqa: BLE001 - not installed or an odd version string
        return None


def adapter_for_type(mtype):
    """gcpu_core adapter for a config.json model_type. With vLLM >= 0.32: vllm32 (vLLM's V2 model runner) for every
    model (Qwen3, Llama and the hybrid Qwen3.5/Qwen4 models). The older vllm adapter decoded "!!!!" on a B300 with
    vLLM's default attention backend there (FlashInfer, planned on the host per batch); it now picks FlashAttention
    itself and refuses FlashInfer. Older vLLM: vllm32 only for
    the hybrid models."""
    v = _vllm_version()
    if v is not None and v >= (0, 32):
        return "vllm32"
    return "vllm32" if str(mtype).startswith(("qwen3_5", "qwen4")) else "vllm"


def model_context(model):
    """The context length the model was made for (config.json), or None if it does not say."""
    c = _json(os.path.join(model_dir(model), "config.json"))
    c = c.get("text_config") or c
    for k in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "max_sequence_length", "n_ctx"):
        v = c.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return int(v)
    return None


def default_max_model_len(model, cap=32768):
    """32768, or the model's own context length if smaller (vLLM refuses a longer one)."""
    ctx = model_context(model)
    return min(cap, ctx) if ctx else cap


def adapter_for(model):
    """gcpu_core adapter for a model directory (see adapter_for_type)."""
    return adapter_for_type(model_type(model))


class ChatTokens:
    """Special ids of one model: eos (at most 8, the engine's limit), tool-call and reasoning delimiters (or None)."""

    def __init__(self, tok, model=None):
        unk = getattr(tok, "unk_token_id", None)

        def one(s):
            i = tok.convert_tokens_to_ids(s)
            return i if isinstance(i, int) and i >= 0 and i != unk else None
        gen = _json(os.path.join(model, "generation_config.json")).get("eos_token_id") if model else None
        ids = [one(s) for s in TURN_ENDS] + (gen if isinstance(gen, list) else [gen]) + [tok.eos_token_id, one("<|endoftext|>")]
        self.eos = tuple(dict.fromkeys(i for i in ids if i is not None))[:8]
        self.tool, self.tool_end = one("<tool_call>"), one("</tool_call>")
        self.think, self.think_end = one("<think>"), one("</think>")
        self.tools = self.tool is not None and self.tool_end is not None
        # OpenAI's harmony format (gpt-oss): <|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final...
        h = {k: one(s) for k, s in (("start", "<|start|>"), ("channel", "<|channel|>"), ("message", "<|message|>"),
                                     ("end", "<|end|>"), ("call", "<|call|>"), ("ret", "<|return|>"))}
        self.harmony = h if all(h[k] is not None for k in ("start", "channel", "message", "end")) else None
        if not self.eos:
            raise ValueError("the tokenizer defines no end-of-turn token")

    def opens_thinking(self, ids):
        """Does this prompt end inside an open <think>? Only the generation prompt counts: what follows the last turn."""
        i = len(ids)
        while i > 0 and ids[i - 1] not in self.eos:
            i -= 1
        tail = ids[i:]
        return self.think is not None and self.think in tail and self.think_end not in tail[tail.index(self.think):]


def _template(d):
    p = os.path.join(d, "chat_template.jinja")
    if os.path.exists(p):
        return open(p, encoding="utf-8").read()
    t = _json(os.path.join(d, "tokenizer_config.json")).get("chat_template") or ""
    return t if isinstance(t, str) else json.dumps(t)


def check_agents(model):
    """Raise Unsupported unless agentd's compiled-in ids, tool-call format and pre-tokenizer are this model's."""
    d = tokenizer_dir(model)
    t = _json(os.path.join(d, "tokenizer.json"))
    if not t:
        raise Unsupported("no readable tokenizer.json in %s" % d)
    have = {a["content"]: a["id"] for a in t.get("added_tokens", [])}
    bad = [s for s, i in AGENT_IDS.items() if have.get(s) != i]
    if bad:
        raise Unsupported("its special tokens are not the Qwen3.5/Qwen4 ones (%s)" % ", ".join(bad[:3]))
    if "<function=" not in _template(d):
        raise Unsupported("its chat template does not use <function=NAME> tool calls")
    pre = t.get("pre_tokenizer") or {}
    split = [p["pattern"].get("Regex") for p in pre.get("pretokenizers", []) if p.get("type") == "Split"]
    if t.get("model", {}).get("type") != "BPE" or split != [AGENT_REGEX]:
        raise Unsupported("its pre-tokenizer is not the one the GPU tokenizer implements")


def agent_table(model, table=None, log=None):
    """Path of GPU tokenizer tables that match the model: `table` if given, else an existing file in sandbox/data, else
    a new one built there. Raises Unsupported if agents cannot run on this model or the given tables are another's."""
    import tok_build
    check_agents(model)
    src = os.path.join(tokenizer_dir(model), "tokenizer.json")
    if table:
        if not tok_build.matches(table, src):
            raise Unsupported("%s was not built from this model's tokenizer" % table)
        return table
    sha = hashlib.sha256(open(src, "rb").read()).hexdigest()[:16]
    own = os.path.join(DATA, "tok-%s.sbxt" % sha)
    for p in (os.path.join(DATA, "qwen4.sbxt"), own):
        if os.path.exists(p) and tok_build.matches(p, src):
            return p
    if log:
        log("building GPU tokenizer tables for %s (once)" % model)
    os.makedirs(DATA, exist_ok=True)
    tok_build.main(src, own)
    if not tok_build.matches(own, src):
        raise Unsupported("the GPU tokenizer tables built from %s do not match it" % src)
    return own
