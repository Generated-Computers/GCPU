"""OpenAI-API tests and latency measurements against a running gcpu_serve (the `openai` python client).

  python test_openai.py [--base http://127.0.0.1:8811/v1] [--out results.json]

Checks: models, plain, text completions (/v1/completions: streaming, echo), n=3, /metrics, streaming (+usage), stop strings,
max_tokens (length), a tool call (streaming and not), a multi-turn conversation with a tool result, parallel requests;
measures time to first token and tokens/s.
"""
import argparse
import concurrent.futures as cf
import json
import statistics
import sys
import time

from openai import OpenAI

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"},
        "days": {"type": "integer", "description": "Forecast days (1 = today)"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file from the project.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def check(name, cond, info=None):
    print(("PASS " if cond else "FAIL ") + name + ("" if info is None else "  " + str(info)[:300]), flush=True)
    return dict(name=name, ok=bool(cond), info=info if isinstance(info, (int, float, str, dict, list, type(None))) else str(info))


def stream_measure(cl, model, messages, max_tokens, **kw):
    """One streaming request: returns dict(ttft, total, n (usage completion tokens), chunks, text, tok_s)."""
    t0 = time.perf_counter()
    first = last = None
    text, nchunks, usage, finish = [], 0, None, None
    for ch in cl.chat.completions.create(model=model, messages=messages, max_tokens=max_tokens, stream=True,
                                         stream_options={"include_usage": True}, **kw):
        if ch.usage:
            usage = ch.usage
        for c in ch.choices:
            if c.delta.content:
                now = time.perf_counter()
                first = first or now
                last = now
                text.append(c.delta.content)
                nchunks += 1
            if c.finish_reason:
                finish = c.finish_reason
    t1 = time.perf_counter()
    n = usage.completion_tokens if usage else None
    return dict(ttft_s=round(first - t0, 4) if first else None, total_s=round(t1 - t0, 3), n=n, chunks=nchunks,
                prompt_tokens=usage.prompt_tokens if usage else None, finish=finish,
                decode_tok_s=round((n - 1) / (last - first), 1) if n and first and last > first else None,
                e2e_tok_s=round(n / (t1 - t0), 1) if n else None, text="".join(text))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8811/v1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cl = OpenAI(base_url=a.base, api_key="none", timeout=600)
    res = []
    models = cl.models.list()
    model = models.data[0].id
    res.append(check("models", len(models.data) == 1, model))

    # plain
    t0 = time.perf_counter()
    r = cl.chat.completions.create(model=model, messages=[{"role": "user", "content": "What is the capital of France? One word."}],
                                   max_tokens=20)
    lat = time.perf_counter() - t0
    res.append(check("plain", "paris" in (r.choices[0].message.content or "").lower() and r.choices[0].finish_reason == "stop",
                     dict(content=r.choices[0].message.content, usage=r.usage.model_dump(), latency_s=round(lat, 3))))
    res.append(check("plain usage", r.usage.prompt_tokens > 0 and r.usage.completion_tokens > 0 and
                     r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens, r.usage.model_dump()))

    # text completions (/v1/completions): no chat template; greedy, so streaming gives the same text
    tc = cl.completions.create(model=model, prompt="The capital of France is", max_tokens=8, temperature=0)
    res.append(check("text completion", tc.object == "text_completion" and "paris" in tc.choices[0].text.lower() and
                     tc.usage.completion_tokens == 8 and tc.choices[0].finish_reason == "length",
                     dict(text=tc.choices[0].text, usage=tc.usage.model_dump())))
    parts = list(cl.completions.create(model=model, prompt="The capital of France is", max_tokens=8, temperature=0,
                                       stream=True, stream_options={"include_usage": True}))
    st = "".join(c.choices[0].text for c in parts if c.choices)
    use = [c.usage for c in parts if c.usage]
    res.append(check("text completion (stream)", st == tc.choices[0].text and use and use[-1].completion_tokens == 8,
                     dict(text=st)))
    ec = cl.completions.create(model=model, prompt="1, 2, 3,", max_tokens=6, temperature=0, echo=True, stop=["7"])
    res.append(check("text completion echo + stop", ec.choices[0].text.startswith("1, 2, 3,") and "7" not in
                     ec.choices[0].text[8:] and ec.choices[0].finish_reason in ("stop", "length"), ec.choices[0].text))

    # n > 1: several sampled choices of one request (their prompt is computed once: prefix cache)
    nr = cl.chat.completions.create(model=model, messages=[{"role": "user", "content": "Name a color. One word."}],
                                    max_tokens=10, n=3, temperature=1.0, seed=7)
    res.append(check("n=3 choices", [c.index for c in nr.choices] == [0, 1, 2] and all(c.message.content for c in nr.choices)
                     and nr.usage.completion_tokens >= 3, [c.message.content for c in nr.choices]))

    # Prometheus metrics (the server root, not /v1)
    import urllib.request
    mt = urllib.request.urlopen(a.base.rstrip("/").rsplit("/v1", 1)[0] + "/metrics", timeout=30).read().decode()
    vals = {ln.split()[0]: float(ln.split()[1]) for ln in mt.splitlines() if ln and not ln.startswith("#")}
    res.append(check("metrics", vals.get("gcpu_engine_decode_steps_total", 0) > 0 and vals.get("gcpu_api_requests_total", 0) >= 3,
                     {k: vals.get(k) for k in ("gcpu_engine_decode_steps_total", "gcpu_api_requests_total",
                                               "gcpu_engine_kv_free_blocks", "gcpu_host_boot_cpu_seconds_since_ready")}))

    # streaming
    m = stream_measure(cl, model, [{"role": "user", "content": "List the first five prime numbers, comma separated."}], 40)
    res.append(check("stream", "2" in m["text"] and "11" in m["text"] and m["finish"] == "stop" and m["n"], m))

    # max_tokens -> length
    r = cl.chat.completions.create(model=model, messages=[{"role": "user", "content": "Write a long essay about the sea."}],
                                   max_tokens=12)
    res.append(check("max_tokens/length", r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 12,
                     dict(finish=r.choices[0].finish_reason, n=r.usage.completion_tokens)))

    # stop strings (non-streaming and streaming)
    msgs = [{"role": "user", "content": "Count from 1 to 10, one number per line, digits only."}]
    r = cl.chat.completions.create(model=model, messages=msgs, max_tokens=60, stop=["5"])
    c = r.choices[0].message.content or ""
    res.append(check("stop string", "5" not in c and "4" in c and r.choices[0].finish_reason == "stop", c))
    m = stream_measure(cl, model, msgs, 60, stop=["\n6"])
    res.append(check("stop string (stream)", "6" not in m["text"] and "5" in m["text"] and m["finish"] == "stop", m["text"]))

    # tool call (non-streaming)
    q = [{"role": "system", "content": "You are a helpful assistant. Use the tools when they help."},
         {"role": "user", "content": "What's the weather in Paris today, in celsius?"}]
    r = cl.chat.completions.create(model=model, messages=q, tools=TOOLS, max_tokens=200)
    tc = r.choices[0].message.tool_calls or []
    args = json.loads(tc[0].function.arguments) if tc else {}
    res.append(check("tool call", r.choices[0].finish_reason == "tool_calls" and tc and tc[0].function.name == "get_weather"
                     and "paris" in str(args.get("city", "")).lower(),
                     dict(finish=r.choices[0].finish_reason, calls=[(t.function.name, t.function.arguments) for t in tc],
                          content=r.choices[0].message.content)))
    res.append(check("tool call typed args", all(not isinstance(v, str) or k != "days" for k, v in args.items()), args))

    # tool call (streaming): assemble deltas the way OpenAI clients do
    calls, finish, stext = {}, None, ""
    for ch in cl.chat.completions.create(model=model, messages=q, tools=TOOLS, max_tokens=200, stream=True):
        for c in ch.choices:
            stext += c.delta.content or ""
            for d in c.delta.tool_calls or []:
                e = calls.setdefault(d.index, {"id": None, "name": "", "arguments": ""})
                e["id"] = d.id or e["id"]
                if d.function:
                    e["name"] += d.function.name or ""
                    e["arguments"] += d.function.arguments or ""
            finish = c.finish_reason or finish
    sc = list(calls.values())
    res.append(check("tool call (stream)", finish == "tool_calls" and sc and sc[0]["name"] == "get_weather" and
                     json.loads(sc[0]["arguments"]).get("city"), dict(finish=finish, calls=sc, content=stext)))

    # multi-turn with a tool result
    if tc:
        q2 = q + [{"role": "assistant", "content": r.choices[0].message.content or "",
                   "tool_calls": [{"id": t.id, "type": "function", "function": {"name": t.function.name, "arguments": t.function.arguments}}
                                  for t in tc]}]
        q2 += [{"role": "tool", "tool_call_id": t.id, "content": json.dumps({"city": "Paris", "temp_c": 17, "sky": "light rain"})}
               for t in tc]
        r2 = cl.chat.completions.create(model=model, messages=q2, tools=TOOLS, max_tokens=150)
        c2 = r2.choices[0].message.content or ""
        res.append(check("multi-turn tool result", "17" in c2 and r2.choices[0].finish_reason == "stop",
                         dict(content=c2, usage=r2.usage.model_dump())))
        q3 = q2 + [{"role": "assistant", "content": c2}, {"role": "user", "content": "And what did the tool say about the sky? Answer in three words."}]
        r3 = cl.chat.completions.create(model=model, messages=q3, max_tokens=30)
        res.append(check("multi-turn follow-up", "rain" in (r3.choices[0].message.content or "").lower(), r3.choices[0].message.content))

    # two tools in one turn
    r = cl.chat.completions.create(model=model, messages=[{"role": "user", "content":
                                   "Get the weather for both Paris and Tokyo (call the tool once per city, in parallel)."}],
                                   tools=TOOLS, max_tokens=300)
    tc = r.choices[0].message.tool_calls or []
    res.append(check("parallel tool calls", len(tc) >= 2 and len({t.id for t in tc}) == len(tc),
                     [(t.function.name, t.function.arguments) for t in tc]))

    # thinking on (reasoning_content), via chat_template_kwargs
    r = cl.chat.completions.create(model=model, messages=[{"role": "user", "content": "Is 91 a prime number? Answer yes or no."}],
                                   max_tokens=600, extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    rc = getattr(r.choices[0].message, "reasoning_content", None) or (r.choices[0].message.model_extra or {}).get("reasoning_content")
    res.append(check("thinking (reasoning_content)", rc and "no" in (r.choices[0].message.content or "").lower(),
                     dict(reasoning_chars=len(rc or ""), content=r.choices[0].message.content, n=r.usage.completion_tokens)))

    # latency: one stream at a time, then 4 in parallel
    prompts = ["Write a 200-word story about a lighthouse keeper.",
               "Explain how a hash table works, in about 200 words.",
               "Write a Python function that parses a CSV line with quoted fields, with comments."]
    single = [stream_measure(cl, model, [{"role": "user", "content": p}], 256) for p in prompts]
    for s in single:
        s.pop("text")
    res.append(check("latency single", all(s["ttft_s"] for s in single), single))
    with cf.ThreadPoolExecutor(4) as ex:
        par = list(ex.map(lambda p: stream_measure(cl, model, [{"role": "user", "content": p}], 256), prompts + prompts[:1]))
    for s in par:
        s.pop("text")
    res.append(check("latency 4 parallel", all(s["ttft_s"] for s in par), par))
    summ = dict(ttft_single_median_s=statistics.median(s["ttft_s"] for s in single),
                decode_tok_s_single=[s["decode_tok_s"] for s in single],
                ttft_parallel4_median_s=statistics.median(s["ttft_s"] for s in par),
                decode_tok_s_parallel4=[s["decode_tok_s"] for s in par],
                aggregate_tok_s_parallel4=round(sum(s["n"] for s in par) / max(s["total_s"] for s in par), 1))
    print(json.dumps(summ), flush=True)
    ok = sum(r["ok"] for r in res)
    print("%d/%d passed" % (ok, len(res)))
    if a.out:
        json.dump(dict(results=res, latency=summ), open(a.out, "w"), indent=1, default=str)
    sys.exit(0 if ok == len(res) else 1)


if __name__ == "__main__":
    main()
