"""Fuzz the memory protection of the GPU-native python3 (sandbox_pass.cpp): whatever happens inside the program, the GPU must
not fault. (A fault ends npy_run with code 4; under MPS it would end every process that shares the GPU.)

  memory    random words of the process memory are overwritten before each program: pointers, types, function pointers,
            reference counts, allocator state (npy_run --corrupt)
  bytecode  programs run code objects with random damage: opcodes, arguments, constants, stack size, exception table

usage: python3 vm/native/npy_fuzz.py memory|bytecode --cubin python.cubin --usr DIR [--gpus 2,3] [--calls 2000] [--seed 1]
       [--words 1-200] [--deadline 4] [--seconds 600]
"""
import argparse
import collections
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time

NPY = os.environ.get("NPY", "/opt/gcpu-data/npy")
# short programs that together use most of the interpreter
PROGRAMS = [
    "print(sum(i * i for i in range(300)), sorted('hello world'), {i: str(i) for i in range(50)}[7])",
    "import json\nx = [{'a': i, 'b': [1.5, None, 't%d' % i]} for i in range(60)]\nprint(len(json.loads(json.dumps(x))))",
    "import re\nprint(re.findall(r'(\\w+)@(\\w+)\\.com', 'ab@cd.com, x@yy.com ' * 20)[-1], re.sub('a+', 'b', 'caaandaab' * 9))",
    "class A:\n    def __init__(s, x): s.x = x\n    def __add__(s, o): return A(s.x + o.x)\n    def __repr__(s): return f'A({s.x!r})'\nprint(sum((A(i) for i in range(80)), A(0)), A([1, {2: 3}]))",
    "import sqlite3\nc = sqlite3.connect(':memory:')\nc.execute('create table t(a, b)')\nc.executemany('insert into t values(?, ?)', [(i, str(i)) for i in range(80)])\nprint(c.execute('select count(*), sum(a) from t where b like \"%7%\"').fetchone())",
    "def g(n):\n    try:\n        yield from (x for x in range(n))\n    finally: print('end')\ntry:\n    for x in g(9):\n        if x == 5: raise ValueError(x)\nexcept ValueError as e: print(repr(e))",
    "import collections, functools, itertools\n@functools.lru_cache\ndef f(n): return n if n < 2 else f(n - 1) + f(n - 2)\nprint(f(80), collections.Counter('mississippi').most_common(2), list(itertools.permutations('abc'))[3])",
    "open('a.txt', 'w').write('line\\n' * 99)\nimport os\nprint(sum(len(l) for l in open('a.txt')), os.listdir('.'), os.stat('a.txt').st_size)\nos.remove('a.txt')",
    "src = 'def f(a, *b, c=1, **d):\\n    return [x for x in b if x > a] + [c, d]\\nprint(f(1, 2, 3, z=4))'\nexec(compile(src, 'x', 'exec'))\nimport ast\nprint(len(ast.dump(ast.parse(src))))",
    "from decimal import Decimal\nfrom fractions import Fraction\nimport math, datetime\nprint(Decimal('1.1') ** 9, Fraction(3, 7) + 1, math.factorial(30), datetime.date(2024, 2, 29).isoformat(), 3 ** 200 % 1007)",
    "import unittest\nclass T(unittest.TestCase):\n    def test_a(s): s.assertEqual(1 + 1, 2)\n    def test_b(s): s.assertIn(3, [1, 2])\nunittest.main(argv=['x'])",
    "import asyncio\nasync def a(n):\n    await asyncio.sleep(0)\n    return n\nasync def m(): return await asyncio.gather(*(a(i) for i in range(5)))\nprint(asyncio.run(m()))",
    "import hashlib, base64, struct\nprint(hashlib.sha256(b'x' * 999).hexdigest(), base64.b64encode(bytes(range(99)))[:9], struct.unpack('<Id', struct.pack('<Id', 7, 2.5)))",
    "import xml.etree.ElementTree as E, textwrap, string\nr = E.fromstring('<a>' + '<b c=\"1\">t</b>' * 20 + '</a>')\nprint(len(r), E.tostring(r)[:20], textwrap.fill('word ' * 40, 30).count('\\n'))",
    "import gc, weakref\nclass N: pass\nns = [N() for _ in range(50)]\nfor i, n in enumerate(ns): n.next = ns[(i + 1) % 50]\nw = weakref.ref(ns[0]); del ns, n\nprint(gc.collect() > 0, w() is None)",
]
# the source of a program that damages the code object of one of these functions and runs it
DAMAGE = r'''
import random, types, marshal, sys
r = random.Random(SEED)
def f0(a, b=2, *c, **d):
    try:
        for i in range(a): b += i if i % 2 else -i
        with open('/dev/null') as h: x = [h, *c]
        return {k: (b, len(x)) for k in 'ab'}
    except ValueError as e: raise KeyError(b) from e
    finally: d.clear()
def f1(n=5):
    def g(x): return x + n
    class K:
        y = n
        def m(self): return super().__repr__(), __class__
    return [g(i) for i in range(n)], K().m()[1].y, f'{n:>4}', (lambda: n)()
def f2(n=4):
    def gen():
        z = yield 1
        yield from range(n)
        return z
    async def co(): return 3
    c = co()
    try: c.send(None)
    except StopIteration as s: v = s.value
    match [n, v]:
        case [int(p), 3]: v = p
        case {'a': 1, **rest}: v = rest
    return list(gen()), v, n < v < 9, not n, -n, ~n, n[0:1] if v == 99 else 'ok'
OPS = [r.randrange(256) for _ in range(9)]
def damage(c):
    k = r.randrange(12)
    b = bytearray(c.co_code)
    if k < 6:
        for _ in range(r.choice([1, 1, 2, 5, 40])): b[r.randrange(len(b))] = r.choice([r.randrange(256), r.choice(OPS), 0, 255, 144])
        return c.replace(co_code=bytes(b))
    if k == 6:
        i = r.randrange(len(b) // 2) * 2
        return c.replace(co_code=bytes(b[:i] + b[i + 2 * r.randrange(1, 6):]) or b'd\0')
    if k == 7: return c.replace(co_stacksize=r.choice([0, 1, 2, 100000]), co_nlocals=c.co_nlocals)
    if k == 8: return c.replace(co_consts=tuple(r.choice([None, 1, (), 'x', c, 1.5, (1, 2)]) for _ in range(r.randrange(len(c.co_consts) + 1))))
    if k == 9: return c.replace(co_exceptiontable=bytes(r.randrange(256) for _ in range(r.randrange(40))))
    if k == 10: return c.replace(co_flags=r.randrange(1 << 11), co_names=c.co_names[:r.randrange(len(c.co_names) + 1)])
    m = bytearray(marshal.dumps(c))
    for _ in range(r.choice([1, 2, 8])): m[r.randrange(len(m))] = r.randrange(256)
    return marshal.loads(bytes(m))
def inner(c, p=0.5):
    cs = tuple(inner(x) if isinstance(x, types.CodeType) else x for x in c.co_consts)
    c = c.replace(co_consts=cs)
    return damage(c) if r.random() < p else c
for f in r.sample([f0, f1, f2], 3):
    for _ in range(3):
        try:
            c = inner(f.__code__, 0.9)
            g = types.FunctionType(c, globals(), 'g', f.__defaults__, tuple(types.CellType(1) for _ in c.co_freevars))
            print(str(g(*[3] * r.randrange(3)))[:60])
        except BaseException as e: print(type(e).__name__)
'''


def worker(gpu, calls, a, out, lock):
    """One npy_run after the other, until every call of this GPU has a result."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CUDA_MPS_PIPE_DIRECTORY=os.path.join(a.tmp, "no-mps"))     # never as a client of somebody's MPS
    base = [NPY + "/bin/npy_run", "--cubin", a.cubin, "--usr", a.usr, "--ram", a.ram, "--deadline", a.deadline]
    batch = os.path.join(a.tmp, "batch" + gpu)
    with open(batch, "w") as f:
        for n, (d, words) in enumerate(calls):
            f.write("%s\t/workspace\tpython3\x1ft.py\n" % d)
    words = calls[0][1]
    at = 0
    while at < len(calls) and time.time() < a.end:
        cmd = base + ["--batch", batch, "--skip", str(at)] + (["--corrupt", "%d,%d" % (a.seed * 1000 + int(gpu), words)] if words else [])
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=open(a.tmp + "/err" + gpu, "w+"), text=True, env=env, errors="replace")
        for line in p.stdout:
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if "hung" in j:
                continue
            with lock:
                out["exit %s" % (j["exit"] if j["exit"] in (0, 1, 134, 137, 139) else "other")] += 1
            at = j["i"] + 1
            if time.time() > a.end:
                break
        if time.time() > a.end:
            p.kill()
            p.wait()
            break
        err = open(a.tmp + "/err" + gpu).read()
        p.wait()
        if at >= len(calls):
            break
        with lock:
            if p.returncode == 9:
                out["could not be interrupted"] += 1
            else:
                out["GPU FAULT" if p.returncode == 4 else "npy_run failed (%s)" % p.returncode] += 1
                print("call %d on GPU %s: %s\n%s" % (at, gpu, " ".join(cmd), err[-400:]), flush=True)
        at += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["memory", "bytecode"])
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--usr", default=NPY + "/fsroot/usr")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--calls", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--words", default="1-200", help="memory: how many words to overwrite (each GPU gets one number of this range)")
    ap.add_argument("--deadline", default="4")
    ap.add_argument("--ram", default="256")
    ap.add_argument("--seconds", type=float, default=1e9, help="stop after this time and report")
    a = ap.parse_args()
    a.end = time.time() + a.seconds
    gpus = a.gpus.split(",")
    lo, hi = (int(x) for x in a.words.split("-"))
    out, lock = collections.Counter(), threading.Lock()
    with tempfile.TemporaryDirectory(prefix="npyfuzz_") as a.tmp:
        os.mkdir(a.tmp + "/no-mps")
        ts = []
        for g, gpu in enumerate(gpus):
            calls = []
            for n in range(a.calls // len(gpus)):
                if a.mode == "memory":
                    d = "%s/p%d" % (a.tmp, n % len(PROGRAMS))
                    src = PROGRAMS[n % len(PROGRAMS)]
                else:
                    d = "%s/b%s_%d" % (a.tmp, gpu, n)
                    src = DAMAGE.replace("SEED", str(a.seed * 1000003 + g * 100003 + n))
                if not os.path.isdir(d):
                    os.mkdir(d)
                    with open(d + "/t.py", "w") as f:
                        f.write(src)
                calls.append((d, 0 if a.mode == "bytecode" else round(lo * (hi / lo) ** (g / max(1, len(gpus) - 1)))))
            ts.append(threading.Thread(target=worker, args=(gpu, calls, a, out, lock)))
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    bad = sum(v for k, v in out.items() if k.startswith(("GPU", "npy_run")))
    print("%s: %d calls: %s" % (a.mode, sum(out.values()), ", ".join("%s: %d" % x for x in sorted(out.items()))))
    print("RESULT:", "FAIL" if bad else "PASS")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
