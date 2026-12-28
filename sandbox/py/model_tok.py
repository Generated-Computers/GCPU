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


def cache_segments(tok, max_tokens=4 << 20, max_entries=1 << 18):
    """Qwen4's chat encoder tokenizes a conversation segment by segment (tokenize_segment(text, allow_special)) and
    concatenates the ids, so a segment's text always gives the same ids. Cache them: the next turn of a conversation
    then tokenizes only its new messages (an 86k-token agent prompt: 20 ms -> 2.3 ms of host time, same ids).
    Entries are keyed by tok.segment_scope as well, which callers set to the tenant (under their encoder lock):
    a tenant cannot tell from timing what another one sent. Least recently used entries go first, beyond max_tokens
    ids or max_entries segments. Returns False (and changes nothing) for a tokenizer without tokenize_segment."""
    f = getattr(tok, "tokenize_segment", None)
    if f is None or getattr(tok, "segment_cache", None) is not None:
        return False
    cache, lock, size = collections.OrderedDict(), threading.Lock(), [0]

    def tokenize_segment(text, *, allow_special=False):
        if not isinstance(text, str):
            return f(text, allow_special=allow_special)
        key = (getattr(tok, "segment_scope", None), bool(allow_special), text)
        with lock:
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
                return hit.tolist()
        ids = f(text, allow_special=allow_special)
        a = array("I", ids)
        with lock:
            if key not in cache:
                cache[key] = a
                size[0] += len(a)
                while cache and (size[0] > max_tokens or len(cache) > max_entries):
                    size[0] -= len(cache.popitem(last=False)[1])
        return ids
    tok.segment_scope = None
    tok.tokenize_segment = tokenize_segment
    tok.segment_cache = cache
    return True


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
    model; the older vllm adapter decodes garbage through the server there (seen on a B300: Qwen3-8B, Qwen3-0.6B
    answered "!!!!"), while vllm32 runs Qwen3, Llama and the hybrid Qwen3.5/Qwen4 models. Older vLLM: vllm32 only for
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
