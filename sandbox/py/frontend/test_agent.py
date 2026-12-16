"""Agent API tests against a running gcpu_serve: small local git repos, one task each (or N concurrent), the
returned diff checked (applies with `git apply` on a fresh clone; the repo's own tests pass; task-specific
checks), plus cancel. Repos are created by this script (trusted), under --dir.

  python test_agent.py --dir SCRATCH [--base http://127.0.0.1:8811] [--concurrent 8] [--cancel] [--out results.json]
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

REPOS = {
    "calc": {
        "files": {
            "calc.py": '"""A tiny calculator."""\n\n\ndef add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n',
            "test_calc.py": "import unittest\n\nfrom calc import add, sub\n\n\nclass TestCalc(unittest.TestCase):\n"
                            "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n\n"
                            "    def test_sub(self):\n        self.assertEqual(sub(5, 3), 2)\n\n\n"
                            "if __name__ == \"__main__\":\n    unittest.main()\n",
            "README.md": "# calc\nA tiny calculator.\n"},
        "prompt": "Add a function mul(a, b) to calc.py that returns the product of a and b, and add a unit test for it "
                  "in test_calc.py. Then run the tests with: python3 -m unittest",
    },
    "fixbug": {
        "files": {
            "textutil.py": 'import re\n\n\ndef slugify(s):\n    """Lowercase, words joined by single dashes, no leading/trailing dashes."""\n'
                           '    s = re.sub(r"[^a-zA-Z0-9]+", "-", s)\n    return s.lower()\n\n\n'
                           'def word_count(s):\n    return len(s.split())\n',
            "test_textutil.py": "import unittest\n\nfrom textutil import slugify, word_count\n\n\nclass T(unittest.TestCase):\n"
                                "    def test_slug_basic(self):\n        self.assertEqual(slugify('Hello World'), 'hello-world')\n\n"
                                "    def test_slug_edges(self):\n        self.assertEqual(slugify('  Hello, World!  '), 'hello-world')\n\n"
                                "    def test_words(self):\n        self.assertEqual(word_count('a b  c'), 3)\n\n\n"
                                "if __name__ == '__main__':\n    unittest.main()\n"},
        "prompt": "The test suite of this repository fails. Run it with `python3 -m unittest`, find the bug and fix the code "
                  "(do not change the tests). Run the tests again to confirm they pass.",
    },
    "rename": {
        "files": {
            "shop/__init__.py": "",
            "shop/cart.py": "def calc_total(items):\n    \"\"\"Sum of price * qty over (price, qty) pairs.\"\"\"\n"
                            "    return sum(p * q for p, q in items)\n",
            "shop/checkout.py": "from shop.cart import calc_total\n\n\ndef checkout(items, tax=0.1):\n"
                                "    total = calc_total(items)\n    return round(total * (1 + tax), 2)\n",
            "shop/report.py": "from shop import cart\n\n\ndef report(orders):\n"
                              "    return [\"%s: %.2f\" % (name, cart.calc_total(items)) for name, items in orders]\n",
            "tests/__init__.py": "",
            "tests/test_shop.py": "import unittest\n\nfrom shop.cart import calc_total\nfrom shop.checkout import checkout\n"
                                  "from shop.report import report\n\n\nclass T(unittest.TestCase):\n"
                                  "    def test_total(self):\n        self.assertEqual(calc_total([(2, 3), (1, 4)]), 10)\n\n"
                                  "    def test_checkout(self):\n        self.assertEqual(checkout([(10, 1)]), 11.0)\n\n"
                                  "    def test_report(self):\n        self.assertEqual(report([('a', [(1, 2)])]), ['a: 2.00'])\n",
            "README.md": "# shop\n\n`shop.cart.calc_total(items)` returns the cart total.\n"},
        "prompt": "Rename the function calc_total to compute_total everywhere in this repository: its definition, every "
                  "call site and import, the tests and the README. Then run the tests with: python3 -m unittest",
    },
    "newdel": {
        "files": {
            "main.py": "def main():\n    print('hello')\n\n\nif __name__ == '__main__':\n    main()\n",
            "legacy_utils.py": "# old helpers, no longer used anywhere\n\n\ndef old_reverse(s):\n    return s[::-1]\n",
            "README.md": "# notes\n"},
        "prompt": "Delete legacy_utils.py (nothing uses it). Create a new module strutil.py with a function "
                  "reverse_words(s) that returns the words of s in reverse order joined by single spaces, and a test file "
                  "test_strutil.py with unittest tests for it. Run the tests with: python3 -m unittest",
    },
    "assets": {
        "files": {
            "README.md": "# assets demo\n\nA project with a logo.\n",
            "assets/logo.png": bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) + bytes(range(256)) * 2,
            "data/big.bin": None,      # 200 KiB of random bytes: binary over the import limit
            "data/huge.txt": None,     # 2 MiB of text: over the 1 MiB file limit
        },
        "prompt": "Add a line 'Logo: assets/logo.png' at the end of README.md, create a file VERSION containing 1.0.1 "
                  "(and a newline), and make a copy of the logo at assets/logo-small.png using the shell command "
                  "cp assets/logo.png assets/logo-small.png",
    },
}


def make_repo(root, name):
    d = os.path.join(root, name)
    if os.path.isdir(os.path.join(d, ".git")):
        return d
    os.makedirs(d, exist_ok=True)
    rnd = random.Random(7)
    for p, data in REPOS[name]["files"].items():
        full = os.path.join(d, p)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if data is None:
            data = bytes(rnd.getrandbits(8) for _ in range(200 << 10)) if p.endswith(".bin") else \
                ("".join("line %d of a large text file\n" % i for i in range(80000))).encode()
        with open(full, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)
    with open(os.path.join(d, ".gitignore"), "w") as f:
        f.write("__pycache__/\n*.pyc\n")
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.com")
    subprocess.run(["git", "init", "-q"], cwd=d, check=True)
    subprocess.run(["git", "add", "-A"], cwd=d, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=d, check=True, env=env)
    return d


def http(base, method, path, body=None, timeout=600):
    req = urllib.request.Request(base + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
            return r.status, (json.loads(data) if r.headers.get("content-type", "").startswith("application/json") else data.decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def follow(base, tid, timeout=900, on_event=None):
    """Read the task's SSE stream until 'done'; return (events, done summary, t_first_event)."""
    t0 = time.time()
    evs, done, first = [], None, None
    req = urllib.request.Request(base + "/v1/agent/tasks/%s/events" % tid)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        kind = None
        for raw in r:
            line = raw.decode().rstrip("\n")
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                d = json.loads(line[6:])
                if kind == "done":
                    done = d
                    break
                first = first or time.time() - t0
                evs.append(d)
                if on_event:
                    on_event(d)
            if time.time() - t0 > timeout:
                break
    return evs, done, first


def git(args, cwd):
    return subprocess.run(["git"] + args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def verify(name, src, scratch, diff_text, diff_bin, info):
    """Apply the diff on a fresh clone and run the checks. Returns (ok, notes)."""
    notes = []
    d = os.path.join(scratch, "verify-%s-%d" % (name, random.randrange(1 << 30)))
    git(["clone", "-q", src, d], scratch)
    pf = d + ".patch"
    patch = diff_bin if info["binary"] else diff_text
    open(pf, "w").write(patch)
    r = git(["apply", "--check", pf], d)
    applies = r.returncode == 0 and bool(patch.strip())
    notes.append("git apply --check: %s" % ("ok" if applies else "FAILED " + r.stderr.decode()[-300:]))
    if not applies:
        return False, notes
    git(["apply", pf], d)
    ok = True

    def test():
        t = subprocess.run([sys.executable, "-I", "-m", "unittest"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=120)
        out = t.stdout.decode()
        notes.append("unittest: rc=%d %s" % (t.returncode, out.strip().splitlines()[-1] if out.strip() else ""))
        return t.returncode == 0

    def has(path, s):
        try:
            return s in open(os.path.join(d, path), encoding="utf-8").read()
        except OSError:
            return False
    files = {f["path"]: f["status"] for f in info["files"]}
    if name == "calc":
        ok &= test() and has("calc.py", "def mul") and has("test_calc.py", "mul(")
    elif name == "fixbug":
        ok &= test() and "test_textutil.py" not in files and files.get("textutil.py") == "M"
    elif name == "rename":
        g = subprocess.run(["grep", "-rn", "calc_total", "--include=*.py", "--include=*.md", "."], cwd=d, stdout=subprocess.PIPE)
        left = g.stdout.decode().strip()
        notes.append("calc_total left: %r" % left[:200])
        ok &= test() and not left and all(has(p, "compute_total") for p in
                                          ("shop/cart.py", "shop/checkout.py", "shop/report.py", "tests/test_shop.py", "README.md"))
    elif name == "newdel":
        ok &= test() and files.get("legacy_utils.py") == "D" and files.get("strutil.py") == "A" and \
            files.get("test_strutil.py") == "A" and "deleted file mode" in diff_text and "new file mode" in diff_text
    elif name == "assets":
        ver = open(os.path.join(d, "VERSION")).read() if os.path.exists(os.path.join(d, "VERSION")) else None
        same = os.path.exists(os.path.join(d, "assets/logo-small.png")) and \
            open(os.path.join(d, "assets/logo-small.png"), "rb").read() == open(os.path.join(d, "assets/logo.png"), "rb").read()
        notes.append("VERSION=%r logo copy identical=%s binary=%s" % (ver, same, info["binary"]))
        ok &= has("README.md", "Logo: assets/logo.png") and (ver or "").strip() == "1.0.1" and same and \
            "assets/logo-small.png" in info["binary"] and "Binary files" in diff_text
    shutil.rmtree(d, ignore_errors=True)
    os.unlink(pf)
    return bool(ok), notes


def run_task(base, scratch, name, src, out, prompt=None, profile="offline", max_new=None):
    t0 = time.time()
    body = dict(prompt=prompt or REPOS[name]["prompt"], repo=src, profile=profile)
    if max_new:
        body["max_new"] = max_new
    st, r = http(base, "POST", "/v1/agent/tasks", body)
    if st != 201:
        out.update(name=name, ok=False, error=r)
        return out
    tid = r["id"]
    t_create = time.time() - t0
    evs, done, first = follow(base, tid)
    t_wall = time.time() - t0
    _, info = http(base, "GET", "/v1/agent/tasks/%s" % tid)
    st1, dj = http(base, "GET", "/v1/agent/tasks/%s/diff?format=json" % tid)
    st2, db = http(base, "GET", "/v1/agent/tasks/%s/diff?format=json&binary=1" % tid)
    ok, notes = (False, ["diff: %s %s" % (st1, dj)]) if st1 != 200 else verify(name, src, scratch, dj["diff"], db["diff"], dj)
    out.update(name=name, id=tid, ok=ok and info["status"] == "finished", status=info["status"], turns=info["turns"],
               calls=info["calls"], placements=info["placements"], final=(info["final"] or "")[:300],
               create_s=round(t_create, 3), first_event_s=round(first, 3) if first else None,
               wall_s=round(t_wall, 2), server_wall_s=info["wall_s"], time_to_start_s=info.get("time_to_start_s"),
               imported=info["workspace"], skipped=[s["path"] for s in info.get("skipped_files", [])],
               diff_files=dj.get("files") if st1 == 200 else None, binary=dj.get("binary") if st1 == 200 else None,
               warnings=dj.get("warnings") if st1 == 200 else None, notes=notes,
               turn_chars=sum(len(e.get("text", "")) for e in evs if e["kind"] in ("TURN", "FINAL")))
    if TOK is not None:                     # generated tokens (approx.: the turn texts re-tokenized, tool-call tags excluded)
        out["gen_tokens"] = sum(len(TOK.encode(e.get("text", ""), add_special_tokens=False))
                                for e in evs if e["kind"] in ("TURN", "FINAL") and "sub" not in e)
    http(base, "DELETE", "/v1/agent/tasks/%s" % tid)
    print(json.dumps({k: out[k] for k in ("name", "ok", "status", "turns", "calls", "placements", "wall_s")}), flush=True)
    return out


def cancel_tests(base, scratch, src, name):
    """1) cancel while the model generates (a long write);
    2) cancel while a tool call runs (an endless python3): it is stopped at once on the GPU. With a host jail (--allow-host-jail)
       the task ends when the jail's call returns.
    Both tasks end with an export. Then a normal task must still run (the slots are free)."""
    out = {}
    # 1: generating
    st, r = http(base, "POST", "/v1/agent/tasks", dict(
        prompt="Write a file /workspace/story.md with a 5000-word story about a lighthouse, in one write call.", repo=src,
        max_new=8192))
    time.sleep(3)
    t0 = time.time()
    _, c = http(base, "POST", "/v1/agent/tasks/%s/cancel" % r["id"])
    info = wait_terminal(base, r["id"])
    out["generating"] = dict(status=info["status"], error=info["error"], turns=info["turns"],
                             cancel_to_terminal_s=round(time.time() - t0, 2), cancel_response=c)
    # 2: a running tool call
    st, r = http(base, "POST", "/v1/agent/tasks", dict(
        prompt="Use the bash tool to run exactly this command: python3 -c 'while True: pass'  -- then report "
               "what it printed.",
        repo=src))
    sent = {}

    def cancel():
        sent["t"] = time.time()
        sent["resp"] = http(base, "POST", "/v1/agent/tasks/%s/cancel" % r["id"])[1]

    def on_event(e):
        if e["kind"] == "TURN" and "timer" not in sent:      # its tool call starts now
            sent["timer"] = threading.Timer(3.0, cancel)
            sent["timer"].start()
    evs, done, _ = follow(base, r["id"], timeout=180, on_event=on_event)
    info = http(base, "GET", "/v1/agent/tasks/%s" % r["id"])[1]
    st, dj = http(base, "GET", "/v1/agent/tasks/%s/diff?format=json" % r["id"])
    out["running_tool"] = dict(status=info["status"], error=info["error"], turns=info["turns"],
                               cancel_to_terminal_s=round(time.time() - sent["t"], 2) if "t" in sent else None,
                               export=info["workspace"]["export"], diff_status=st)
    after = run_task(base, scratch, name, src, {})
    out["next_task_ok"] = after.get("ok")
    out["ok"] = out["generating"]["status"] == "cancelled" and out["running_tool"]["status"] == "cancelled" \
        and st == 200 and after.get("ok")
    print(json.dumps(dict(cancel=out)), flush=True)
    return out


def wait_terminal(base, tid, timeout=180):
    t0 = time.time()
    info = None
    while time.time() - t0 < timeout:
        info = http(base, "GET", "/v1/agent/tasks/%s" % tid)[1]
        if info["status"] in ("cancelled", "finished", "failed"):
            break
        time.sleep(0.2)
    return info


def ref_tests(base, scratch):
    """ref = a branch, and ref = a commit id (fetched alone): the imported tree must be that ref's."""
    d = os.path.join(scratch, "repos", "refs")
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.com")
    if not os.path.isdir(os.path.join(d, ".git")):
        os.makedirs(d)
        run = lambda *c: subprocess.run(list(c), cwd=d, check=True, env=env, stdout=subprocess.PIPE)  # noqa: E731
        run("git", "init", "-q", "-b", "main")
        open(os.path.join(d, "a.txt"), "w").write("v1\n")
        run("git", "add", "-A"); run("git", "commit", "-qm", "v1")
        run("git", "checkout", "-qb", "feature")
        open(os.path.join(d, "b.txt"), "w").write("feature file\n")
        run("git", "add", "-A"); run("git", "commit", "-qm", "feature")
        run("git", "checkout", "-q", "main")
        open(os.path.join(d, "a.txt"), "w").write("v2\n")
        run("git", "add", "-A"); run("git", "commit", "-qm", "v2")
    sha_v1 = subprocess.run(["git", "rev-parse", "HEAD~1"], cwd=d, stdout=subprocess.PIPE).stdout.decode().strip()
    out = {}
    for label, ref, want_files, want_a in (("branch", "feature", 2, "v1"), ("commit", sha_v1, 1, "v1"), ("default", None, 1, "v2")):
        st, r = http(base, "POST", "/v1/agent/tasks", dict(prompt="Print the content of a.txt with the read tool, then stop.",
                                                            repo=d, ref=ref, profile="gpu-only"))
        if st != 201:
            out[label] = dict(ok=False, error=r)
            continue
        info = wait_terminal(base, r["id"])
        ok = info["workspace"]["imported_files"] == want_files + 1 or info["workspace"]["imported_files"] == want_files
        out[label] = dict(ok=ok and want_a in (info["final"] or ""), imported=info["workspace"]["imported_files"],
                          commit=info["commit"], final=(info["final"] or "")[:100])
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    print(json.dumps(dict(refs=out)), flush=True)
    return out


TOK = None


def api_probe(base, stop_ev, out):
    """OpenAI streaming requests, one after another, while agent tasks run: TTFT and decode tok/s on the API lane."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from openai import OpenAI
    from test_openai import stream_measure
    cl = OpenAI(base_url=base + "/v1", api_key="none", timeout=600)
    model = cl.models.list().data[0].id
    while not stop_ev.is_set():
        m = stream_measure(cl, model, [{"role": "user", "content": "Explain what a mutex is in about 120 words."}], 160)
        m.pop("text")
        out.append(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8811")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--repos", default="calc,fixbug,rename,newdel,assets")
    ap.add_argument("--concurrent", type=int, default=0, help="also run N tasks at once (repos round-robin)")
    ap.add_argument("--cancel", action="store_true", help="also test cancel")
    ap.add_argument("--skip-serial", action="store_true")
    ap.add_argument("--refs", action="store_true", help="also test ref= (a branch and a commit id)")
    ap.add_argument("--api-probe", action="store_true", help="during the concurrent run, also stream OpenAI requests")
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir, to count generated tokens (approx.)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global TOK
    if a.tokenizer:
        from transformers import AutoTokenizer
        TOK = AutoTokenizer.from_pretrained(a.tokenizer)
    os.makedirs(a.dir, exist_ok=True)
    names = a.repos.split(",")
    srcs = {n: make_repo(os.path.join(a.dir, "repos"), n) for n in names}
    res = dict(serial=[], concurrent=None, cancel=None)
    stats0 = http(a.base, "GET", "/v1/gcpu/stats")[1]
    if not a.skip_serial:
        for n in names:
            res["serial"].append(run_task(a.base, a.dir, n, srcs[n], {}))
    stats1 = http(a.base, "GET", "/v1/gcpu/stats")[1]
    res["cpu_serial"] = dict(before=stats0["cpu"], after=stats1["cpu"])
    if a.cancel:
        res["cancel"] = cancel_tests(a.base, a.dir, srcs[names[0]], names[0])
    if a.refs:
        res["refs"] = ref_tests(a.base, a.dir)
    if a.concurrent:
        outs = [dict() for _ in range(a.concurrent)]
        ths = [threading.Thread(target=run_task, args=(a.base, a.dir, names[i % len(names)], srcs[names[i % len(names)]], outs[i]))
               for i in range(a.concurrent)]
        probe, pstop = [], threading.Event()
        pth = threading.Thread(target=api_probe, args=(a.base, pstop, probe)) if a.api_probe else None
        t0 = time.time()
        for t in ths:
            t.start()
        if pth:
            time.sleep(1.0)
            pth.start()
        for t in ths:
            t.join()
        t_all = time.time() - t0
        if pth:
            pstop.set()
            pth.join()
        stats2 = http(a.base, "GET", "/v1/gcpu/stats")[1]
        res["concurrent"] = dict(n=a.concurrent, wall_s=round(t_all, 2), tasks=outs, api_probe=probe,
                                 gen_tokens=sum(o.get("gen_tokens", 0) for o in outs),
                                 agg_tok_s=round(sum(o.get("gen_tokens", 0) for o in outs) / t_all, 1),
                                 ok=sum(1 for o in outs if o.get("ok")),
                                 cpu=dict(before=stats1["cpu"], after=stats2["cpu"]),
                                 agentd=stats2["agentd"])
        print(json.dumps(dict(concurrent=a.concurrent, ok=res["concurrent"]["ok"], wall_s=res["concurrent"]["wall_s"])), flush=True)
    res["stats_end"] = http(a.base, "GET", "/v1/gcpu/stats")[1]
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=str)
    ok = all(o.get("ok") for o in res["serial"]) and (not res["concurrent"] or res["concurrent"]["ok"] == a.concurrent) and \
        (not res["cancel"] or res["cancel"]["ok"]) and (not res.get("refs") or res["refs"]["ok"])
    print("ALL OK" if ok else "SOME FAILED")


if __name__ == "__main__":
    main()
