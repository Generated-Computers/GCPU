"""Model-specific tokens of the chat API and the agent check (no GPU).

    python sandbox/tests/test_model_tok.py [MODEL_DIR ...]

Without arguments: the output parser on a stub tokenizer. With model directories (they need transformers): also that
the prompt of each model is understood (thinking on / off, stop tokens, tool calls round trip through its own template),
and what the agent check says about it.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(os.path.dirname(HERE), "py")
sys.path[:0] = [os.path.join(PY, "frontend"), PY, os.path.join(os.path.dirname(os.path.dirname(HERE)), "core")]
import model_tok  # noqa: E402
from openai_api import OutputParser, parse_tool_call  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
ARGS = {"city": "Paris", "days": 2}


class Stub:
    """One token per character; special tokens have their own ids."""

    def __init__(self, special, eos):
        self.special, self.unk_token_id = special, None
        self.names = {i: s for s, i in special.items()}
        self.eos_token_id = special[eos]

    def convert_tokens_to_ids(self, s):
        return self.special.get(s)

    def encode(self, s):
        out = []
        while s:
            k = next((k for k in self.special if s.startswith(k)), None)
            out.append(self.special[k] if k else 1000 + ord(s[0]))
            s = s[len(k) if k else 1:]
        return out

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i - 1000) if i not in self.names else ("" if skip_special_tokens else self.names[i]) for i in ids)


def parse(tok, ct, ids, thinking, tools=TOOLS):
    p = OutputParser(tok, ct, thinking, tools)
    for i in ids:
        p.push(i)
    p.finish()
    return p.reasoning.strip(), p.content.strip(), [(c["name"], c["arguments"]) for c in p.tool_calls]


def stub_tests():
    sp = {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3, "<tool_call>": 4, "</tool_call>": 5, "<think>": 6, "</think>": 7}
    t = Stub(sp, "<|im_end|>")
    ct = model_tok.ChatTokens(t)
    assert ct.eos == (2, 3) and ct.tools
    xml = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"
    js = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}\n</tool_call>'
    for call in (xml, js):
        assert parse(t, ct, t.encode("ok\n" + call + "<|im_end|>"), False) == ("", "ok", [("get_weather", ARGS)]), call
        assert parse(t, ct, t.encode("<think>hm</think>" + call), False) == ("hm", "", [("get_weather", ARGS)]), call
        assert parse(t, ct, t.encode("hm</think>" + call), True) == ("hm", "", [("get_weather", ARGS)]), call
    assert parse(t, ct, t.encode(js + js), False)[2] == [("get_weather", ARGS)] * 2
    assert parse_tool_call('{"name": "f", "arguments": "{\\"a\\": 1}"}', {}) == [dict(name="f", arguments={"a": 1})]
    for bad in ('{"name": "f", "arguments": [1]}', '{"name": 3, "arguments": {}}', '{"name": "f"', "{}", "", "f(1)"):
        assert parse_tool_call(bad, {}) == [], bad
    # a value may hold tool-call markup (an agent editing a parser): it runs to the last closing tag
    code = "x = '</parameter>'\ny = '</function>'"
    tricky = ("<tool_call>\n<function=write_file>\n<parameter=path>\np.py\n</parameter>\n<parameter=content>\n" + code +
              "\n</parameter>\n</function>\n</tool_call>")
    assert parse(t, ct, t.encode(tricky), False)[2] == [("write_file", {"path": "p.py", "content": code})]
    nan = xml.replace("<parameter=days>\n2\n", "<parameter=days>\nnan\n")
    assert parse(t, ct, t.encode(nan), False)[2] == [("get_weather", {"city": "Paris", "days": "nan"})]
    tl = [{"type": "function", "function": dict(TOOLS[0]["function"], parameters={"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "number"}}})}]
    assert parse(t, ct, t.encode(nan), False, tl)[2] == [("get_weather", {"city": "Paris", "days": "nan"})]   # no NaN in JSON
    assert parse(t, ct, t.encode(xml), False, None)[2] == []      # no tools in the request (or tool_choice none): text
    r = parse(t, ct, t.encode("<tool_call>{broken</tool_call>"), False)
    assert r == ("", "<tool_call>{broken</tool_call>", []), r                          # malformed: visible as text
    gen = "<|im_end|>\n<|im_start|>assistant\n"
    for prompt, want in ((gen, False), (gen + "<think>\n", True), (gen + "<think>\n\n</think>\n\n", False),
                         ("<think> in the user's text" + gen, False), ("a</think>" + gen + "<think>", True)):
        assert ct.opens_thinking(t.encode(prompt)) is want, prompt
    ll = Stub({"<|eot_id|>": 1, "<|end_of_text|>": 2}, "<|end_of_text|>")               # a tokenizer without these tokens
    cl = model_tok.ChatTokens(ll)
    assert cl.eos == (1, 2) and not cl.tools and cl.think is None and not cl.opens_thinking(ll.encode("hi<|eot_id|>"))
    assert parse(ll, cl, ll.encode("plain <think> text<|eot_id|>"), False, None) == ("", "plain <think> text", [])
    # OpenAI harmony format (gpt-oss): channels, not <think> / <tool_call>
    hs = {"<|start|>": 20, "<|channel|>": 21, "<|message|>": 22, "<|end|>": 23, "<|return|>": 24, "<|call|>": 25,
          "<|constrain|>": 26}
    th = Stub(hs, "<|return|>")
    ch = model_tok.ChatTokens(th)
    assert ch.harmony and not ch.tools
    a = th.encode("<|channel|>analysis<|message|>think hard<|end|><|start|>assistant<|channel|>final<|message|>Paris<|return|>")
    assert parse(th, ch, a, False) == ("think hard", "Paris", []), parse(th, ch, a, False)
    c = th.encode('<|channel|>analysis<|message|>need it<|end|><|start|>assistant<|channel|>commentary '
                  'to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris", "days": 2}<|call|>')
    assert parse(th, ch, c, False) == ("need it", "", [("get_weather", ARGS)]), parse(th, ch, c, False)
    assert parse(th, ch, c, False, tools=None)[1] == '{"city": "Paris", "days": 2}'     # no tools asked: text
    assert parse(th, ch, th.encode("plain words"), False) == ("", "plain words", [])
    assert parse(th, ch, th.encode("<|channel|>final<|message|>cut off"), False) == ("", "cut off", [])
    print("PASS stub tokenizer: tool calls (XML and JSON), thinking, stop tokens, models without these tokens, harmony")

    class Seg:                                       # a segment tokenizer (Qwen4's API) that counts its calls
        calls = 0

        def tokenize_segment(self, text, *, allow_special=False):
            Seg.calls += 1
            return [ord(c) for c in text]
    sg = Seg()
    assert model_tok.cache_segments(sg, max_entries=3) == "segments" and model_tok.cache_segments(sg) is False
    sg.segment_scope = "A"
    assert sg.tokenize_segment("ab") == [97, 98] and sg.tokenize_segment("ab") == [97, 98] and Seg.calls == 1
    sg.segment_scope = "B"                           # another tenant: its own entries
    assert sg.tokenize_segment("ab") == [97, 98] and Seg.calls == 2
    for t in ("c", "d", "e"):
        sg.tokenize_segment(t)
    assert len(sg.segment_cache) == 3
    sg.segment_scope = "A"                           # evicted (least recently used)
    assert sg.tokenize_segment("ab") == [97, 98] and Seg.calls == 6
    print("PASS token cache: hits, per-tenant entries, eviction")


def model_tests(d):
    from transformers import AutoTokenizer
    td = model_tok.tokenizer_dir(d)
    tok = AutoTokenizer.from_pretrained(td)
    ct = model_tok.ChatTokens(tok, td)
    ids = lambda m, **kw: list(tok.apply_chat_template(m, tokenize=True, return_dict=False, **kw))  # noqa: E731
    q = [{"role": "user", "content": "Weather in Paris?"}]
    off, on = (ids(q, add_generation_prompt=True, enable_thinking=x) for x in (False, True))
    assert not ct.opens_thinking(off)
    if ct.tools:
        # the model's own rendering of an assistant turn with a tool call, parsed as if it had generated it
        call = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": ARGS}}]}
        base = ids(q, tools=TOOLS, add_generation_prompt=False, enable_thinking=False)
        full = ids(q + [call], tools=TOOLS, add_generation_prompt=False, enable_thinking=False)
        assert full[:len(base)] == base
        i = len(base) + full[len(base):].index(ct.tool)
        assert parse(tok, ct, full[i:], False) == ("", "", [("get_weather", ARGS)]), tok.decode(full[i:])
        assert any(x in ct.eos for x in full[i:]), "its turn end is not a stop token"
    # the prompt token cache: same ids as the plain tokenizer, turn after turn
    cached = AutoTokenizer.from_pretrained(td)
    mode = model_tok.cache_segments(cached)
    conv = list(q)
    for k in range(4):
        if ct.tools:
            conv += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "c%d" % k, "function": {
                     "name": "get_weather", "arguments": ARGS}}]}, {"role": "tool", "tool_call_id": "c%d" % k, "content": "17 C\n"}]
        else:
            conv += [{"role": "assistant", "content": "Answer %d. \u2014 \U0001f642" % k}, {"role": "user", "content": " more  \n"}]
        kw = dict(tools=TOOLS) if ct.tools else {}
        want = ids(conv, add_generation_prompt=not ct.tools, enable_thinking=False, **kw)
        got = list(cached.apply_chat_template(conv, tokenize=True, add_generation_prompt=not ct.tools, enable_thinking=False, **kw))
        assert got == want, (k, mode)
    try:
        agents = "agents: yes, " + os.path.basename(model_tok.agent_table(d, log=print))
    except model_tok.Unsupported as ex:
        agents = "agents: no, " + str(ex)
    print("PASS %s  adapter %s  eos %s  tools %s  thinking prompt %s  token cache %s  %s" % (
        d.rstrip("/").split("models--")[-1][:40], model_tok.adapter_for(d), list(ct.eos), ct.tools, ct.opens_thinking(on), mode, agents))


if __name__ == "__main__":
    stub_tests()
    for m in sys.argv[1:]:
        model_tests(m)
