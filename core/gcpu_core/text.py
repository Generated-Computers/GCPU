"""Client-side text: the chat template, tokenization and detokenization run in the client process; the engine's
rings carry token ids only, so text processing never needs the server's CPU (it scales with the clients).

    from gcpu_core.rdma import RdmaClient
    from gcpu_core.text import TextClient
    tc = TextClient(RdmaClient.from_endpoint("/dev/shm/gcpu0.rdma"), "/path/to/model")
    for piece in tc.stream("Explain RDMA in one sentence.", max_new=64):
        print(piece, end="", flush=True)

Works with any client transport (gcpu_core.abi.Client locally, gcpu_core.rdma.RdmaClient over the network).
"""
import itertools
import os
import time

from . import abi


def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def stop_ids(tok, path=None):
    """EOS ids of the model (tokenizer and generation_config), e.g. Llama-3's <|eot_id|> and <|end_of_text|>."""
    ids = set()
    for x in (tok.eos_token_id,):
        if x is not None:
            ids.add(int(x))
    try:
        from transformers import GenerationConfig
        g = GenerationConfig.from_pretrained(path or tok.name_or_path)
        e = g.eos_token_id
        ids.update([int(e)] if isinstance(e, int) else [int(v) for v in (e or [])])
    except Exception:
        pass
    return sorted(ids)[:abi.MAX_EOS]


class Detokenizer:
    """Incremental detokenization of one output stream (the prefix/read-offset method vLLM uses): emits text once
    it is stable, never a partial multi-byte character."""

    def __init__(self, tok, prompt_tail=()):
        self.tok, self.ids = tok, list(prompt_tail)
        self.p = 0                   # decode from here (a few tokens of context so spaces come out right)
        self.r = len(self.ids)       # text up to here has been emitted

    def push(self, token_id):
        self.ids.append(int(token_id))
        prefix = self.tok.decode(self.ids[self.p:self.r], skip_special_tokens=True)
        full = self.tok.decode(self.ids[self.p:], skip_special_tokens=True)
        if len(full) > len(prefix) and not full.endswith("�"):
            self.p, self.r = self.r, len(self.ids)
            return full[len(prefix):]
        return ""


class TextClient:
    """Text in, text out, through a token-id client."""

    def __init__(self, client, model_path, chat=True):
        self.c, self.tok, self.chat = client, load_tokenizer(model_path), chat
        self.eos = stop_ids(self.tok, model_path)
        self._ids = itertools.count((os.getpid() & 0xFFFF) << 32 | int(time.time()) & 0xFFFFFFF)

    def encode(self, prompt):
        """A user message (str), a message list, or raw text (chat=False) -> token ids."""
        if not self.chat:
            return self.tok.encode(prompt)
        msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=False)

    def stream(self, prompt, max_new=256, temperature=0.0, seed=0, poll_s=0.0002, timeout_s=600, **kw):
        """Yield text pieces as tokens arrive."""
        rid = next(self._ids)
        self.c.submit(rid, self.encode(prompt), max_new, temperature=temperature, seed=seed, eos=self.eos, **kw)
        d, t0 = Detokenizer(self.tok), time.time()
        while True:
            recs = [r for r in self.c.poll() if r[0] == rid]
            for _, idx, token, fl in recs:
                if fl & (abi.TOK_REJECTED | abi.TOK_CANCELLED):
                    raise RuntimeError(f"request {'rejected' if fl & abi.TOK_REJECTED else 'cancelled'} ({token})")
                if not fl & abi.TOK_EOS:
                    piece = d.push(token)
                    if piece:
                        yield piece
                if fl & abi.TOK_FINAL:
                    return
            if not recs:
                if time.time() - t0 > timeout_s:
                    self.c.cancel(rid)
                    raise TimeoutError("no answer")
                time.sleep(poll_s)

    def generate(self, prompt, **kw):
        return "".join(self.stream(prompt, **kw))


def main(argv=None):
    """python -m gcpu_core.text --endpoint /dev/shm/gcpu0.rdma --model PATH "your question"   (or --shm gcpu0)"""
    import argparse
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", help="gcpu-rdma endpoint file (remote engine)")
    ap.add_argument("--shm", help="local engine region name")
    ap.add_argument("--model", required=True, help="tokenizer (the engine's model directory)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("prompt", nargs="+")
    a = ap.parse_args(argv)
    if a.endpoint:
        from .rdma import RdmaClient
        c = RdmaClient.from_endpoint(a.endpoint)
    else:
        c = abi.Client(a.shm or "gcpu0")
    try:
        for piece in TextClient(c, a.model).stream(" ".join(a.prompt), max_new=a.max_new, temperature=a.temperature):
            sys.stdout.write(piece)
            sys.stdout.flush()
        print()
    finally:
        c.close()


if __name__ == "__main__":
    main()
