"""Programs that could crash GPU python3 (deep C recursion, memory exhaustion, wild memory accesses): each must end as an
error of that call.

A GPU fault is worse than a failed call: every process that shares the GPU through MPS gets it, the model server included.
So after each program agentd must still be alive and python3 must work. Same setup and usage as agentd_stuck.py.
"""
import argparse
import ctypes
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SBX = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(SBX, "py")]
NEST = "x = []\nfor _ in range(100000): x = [x]\n"
CASES = {
    "recursion": "def f(n): return f(n + 1)\nf(0)",
    "recursion_limit": "import sys\nsys.setrecursionlimit(10**9)\ndef f(n): return f(n + 1)\nf(0)",
    "repr": NEST + "print(len(repr(x)))",
    "str_dict": "d = {}\nfor _ in range(100000): d = {1: d}\nprint(len(str(d)))",
    "compare": NEST + "y = []\nfor _ in range(100000): y = [y]\nprint(x == y)",
    "dealloc": NEST + "del x\nprint('freed')",
    "hash_tuple": "t = ()\nfor _ in range(100000): t = (t,)\nprint(hash(t) != 0)",
    "json_loads": "import json\njson.loads('[' * 100000 + ']' * 100000)",
    "json_dumps": NEST + "import json\nprint(len(json.dumps(x)))",
    "pickle": NEST + "import pickle\nprint(len(pickle.dumps(x)))",
    "deepcopy": NEST + "import copy\ncopy.deepcopy(x)",
    "parens": "compile('(' * 5000 + ')' * 5000, 'x', 'eval')",
    "parens_150": "print(compile('(' * 150 + '1' + ')' * 150, 'x', 'eval') is not None)",
    "unary": "compile('-' * 50000 + '1', 'x', 'eval')",
    "attributes": "compile('a' + '.b' * 50000, 'x', 'eval')",
    "binary": "compile('+'.join(['1'] * 50000), 'x', 'eval')",
    "nested_calls": "compile('f(' * 90 + ')' * 90, 'x', 'eval'); print('ok')",
    "nested_if": "src = ''.join(' ' * i + 'if 1:\\n' for i in range(95)) + ' ' * 95 + 'pass\\n'\ncompile(src, 'x', 'exec'); print('ok')",
    "nested_functions": "src = ''.join(' ' * i + 'def f():\\n' for i in range(95)) + ' ' * 95 + 'pass\\n'\ncompile(src, 'x', 'exec'); print('ok')",
    "comprehensions": "s = 'x'\nfor _ in range(60): s = '[' + s + ' for x in y]'\ncompile(s, 'x', 'eval'); print('ok')",
    "ast": "import ast\nprint(len(ast.dump(ast.parse('-' * 900 + '1'))))",
    "literal_eval": "import ast\nast.literal_eval('[' * 190 + ']' * 190)",
    "regex_nested": "import re\nre.compile('(' * 5000 + ')' * 5000)",
    "regex_groups": "import re\nre.compile('(?:' * 90 + 'a' + ')*' * 90).match('a' * 100); print('ok')",
    "isinstance": "t = int\nfor _ in range(100000): t = (t,)\nprint(isinstance('', t))",
    "getattr": "class A:\n    def __getattr__(self, n): return getattr(self, n)\nA().x",
    "str_method": "class A:\n    def __str__(self): return str(self)\nstr(A())",
    "repr_method": "class A:\n    def __repr__(self): return repr([self])\nrepr(A())",
    "eq_method": "class A:\n    def __eq__(self, o): return [self] == [o]\nA() == A()",
    "call": "class A: pass\nA.__call__ = A()\nA()()",
    "sort_key": "def k(x): return sorted([1, 2], key=k)\nk(1)",
    "map_chain": "it = iter([1])\nfor _ in range(100000): it = map(int, it)\nprint(next(it))",
    "chain": "import itertools\nit = iter([1])\nfor _ in range(100000): it = itertools.chain(it)\nprint(next(it))",
    "exceptions": "def f(n):\n    try: raise ValueError\n    except ValueError: f(n + 1)\nf(0)",
    "exception_chain": "e = None\nfor i in range(100000):\n    n = ValueError(i); n.__context__ = e; e = n\nraise e",
    "generator": "def g(n):\n    yield from g(n + 1)\nlist(g(0))",
    "xml": "import xml.etree.ElementTree as E\nr = E.fromstring('<a>' * 20000 + '</a>' * 20000); print(len(E.tostring(r)))",
    "format": "print('{:{}}'.format(1, 10)); print(('{0' + '[0]' * 10000 + '}').format([1]))",
    "memory": "x = []\nwhile True: x.append(bytearray(1 << 20))",
    "memory_str": "x = 'a'\nwhile True: x += x",
    "memory_int": "x = 1 << (1 << 33)",
    "memory_ints": "x = list(range(10 ** 9))",
    "memory_catch": "x = []\ntry:\n    while True: x.append(bytearray(1 << 16))\nexcept MemoryError: print('caught', len(x) > 100)",
    "sqlite_nested": "import sqlite3\nsqlite3.connect(':memory:').execute('select ' + '(' * 900 + '1' + ')' * 900)",
    "sqlite_expr": "import sqlite3\nprint(sqlite3.connect(':memory:').execute('select ' + '+'.join(['1'] * 900)).fetchone())",
    "sqlite_cte": "import sqlite3\nprint(sqlite3.connect(':memory:').execute('with recursive c(x) as (select 1 union all select x+1 from c where x<10000) select sum(x) from c').fetchone())",
    "decimal": "from decimal import *\ngetcontext().prec = 20000\nprint(len(str(Decimal(2).sqrt())))",
    "int_str": "import sys\nsys.set_int_max_str_digits(0)\nprint(len(str(3 ** 100000)))",
}
# Programs that read or write memory that is not theirs: damaged bytecode, and ordinary Python that gets CPython to do it. (They
# crash the normal CPython too.) The memory protection (vm/native/sandbox_pass.cpp) ends them with "Segmentation fault";
# vm/native/npy_fuzz.py tests it with thousands of random ones.
CODE = """import types, opcode
O = opcode.opmap
def run(ops, consts=(None,), names=(), varnames=(), stack=8, exc=b''):
    bc = b''.join(bytes([O[o], x]) + b'\\0\\0' * opcode._inline_cache_entries[O[o]] for o, x in [('RESUME', 0)] + ops)
    c = types.CodeType(0, 0, 0, len(varnames), stack, 3, bc, consts, names, varnames, 'x', 'x', 'x', 1, b'', exc, (), ())
    print('returned', type(types.FunctionType(c, {})()))
"""
WILD = {
    "bytecode_consts": "c = (lambda: 0).__code__\nexec(c.replace(co_code=bytes([100, 255] * 4), co_consts=()))",
    "bytecode_names": CODE + "run([('LOAD_GLOBAL', 200), ('RETURN_VALUE', 0)])",
    "bytecode_local": CODE + "run([('LOAD_FAST', 250), ('RETURN_VALUE', 0)])",
    "bytecode_unset": CODE + "run([('LOAD_FAST', 0), ('RETURN_VALUE', 0)], varnames=('a',))",
    "bytecode_jump": CODE + "run([('EXTENDED_ARG', 255), ('EXTENDED_ARG', 255), ('JUMP_FORWARD', 255)])",
    "bytecode_no_end": CODE + "run([('NOP', 0)])",
    "bytecode_null": CODE + "run([('PUSH_NULL', 0), ('LOAD_ATTR', 0), ('RETURN_VALUE', 0)], names=('x',))",
    "bytecode_types": CODE + "run([('LOAD_CONST', 0), ('LOAD_CONST', 0), ('LIST_APPEND', 1), ('RETURN_VALUE', 0)], consts=(5,))",
    "bytecode_call": CODE + "run([('LOAD_CONST', 0), ('LOAD_CONST', 0), ('BINARY_OP', 255), ('RETURN_VALUE', 0)], consts=(5,))",
    "bytecode_iter": CODE + "run([('LOAD_CONST', 0), ('FOR_ITER', 1), ('RETURN_VALUE', 0), ('RETURN_VALUE', 0)], consts=(5,))",
    "bytecode_pops": CODE + "run([('POP_TOP', 0)] * 200 + [('LOAD_CONST', 0), ('RETURN_VALUE', 0)])",
    "bytecode_pushes": CODE + "run([('LOAD_CONST', 0)] * 60000 + [('RETURN_VALUE', 0)], stack=1)",
    "bytecode_pyc": CODE + "import marshal\nb = marshal.dumps((lambda: 12345).__code__)\ni = b.index(bytes([O['RETURN_CONST'], 1]))\nexec(marshal.loads(b[:i + 1] + b'\\xff' + b[i + 2:]))",
    "gc_referrers": "import gc\ndef g():\n    m = object()\n    yield m\n    [t] = [x for x in gc.get_referrers(m) if type(x) is tuple]\n    print(t[1])\ntuple(g())",
    "read_null": "import faulthandler\nfaulthandler._read_null()",
    "dir_fd": "import os\ntry: os.stat('x', dir_fd=99999999)\nexcept OSError as e: print(e)",
    "truncate": "f = open('/tmp/f', 'wb')\nfor n in (2 ** 31 - 5, 2 ** 32 - 10, 2 ** 40):\n    try: f.truncate(n)\n    except OSError as e: print(e)\nprint(f.seek(0, 2))",
    "pwrite": "import os\nf = os.open('/tmp/f', os.O_RDWR | os.O_CREAT)\nfor n in (2 ** 32 - 10, 2 ** 40):\n    try: os.pwrite(f, b'x', n)\n    except OSError as e: print(e)\nprint(os.fstat(f).st_size)",
}
CASES.update(WILD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokdir")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--only")
    ap.add_argument("--repeat", type=int, default=270, help="crashes in a row: more than gcpu_serve has threads (256)")
    a = ap.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=a.gpu, AGENTD_GPU_ONLY="1", AGENTD_NPY_MPS="1", AGENTD_PY_SLOTS="1", AGENTD_CALL_DEADLINE_S="60")
    import agentd_host
    from agentd_fake import FakeEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokdir)
    ids = lambda t: list(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
    names = [n for n in CASES if not a.only or n in a.only.split(",")]
    for k in range(a.repeat if not a.only or "again" in a.only else 0):
        names.append("bytecode_again%d" % k)
        CASES[names[-1]] = WILD["bytecode_consts"]
    cmds = [("ok", "python3 -c 'print(6*7)'")]
    for n in names:
        cmds += [(n, "python3 - <<'EOF' 2>&1 | tail -c 300\n%s\nEOF" % CASES[n]), ("ok", "python3 -c 'print(6*7)'")]
    shm = "agentd_crash%d" % os.getpid()
    eng = FakeEngine(shm + "_engine")
    L = ctypes.CDLL(agentd_host.LIB)
    L.agentd_start.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32,
                               ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
    h = ctypes.c_void_p()
    lane = L.agentd_start(eng.ptr, shm.encode(), os.path.join(SBX, "data", "qwen4.sbxt").encode(), 1, 0, 4096, 32 << 20,
                          32 << 20, 32768, ctypes.byref(h))
    assert lane >= 0 and L.pyvm_enabled(), "agentd or python3 did not start"
    cl = agentd_host.Client(shm)
    pre = ids("<|im_start|>system\nYou are a coding agent.<|im_end|>\n")
    prompt = pre + ids("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think></think>")
    bad, dead = [], False
    for n, (name, cmd) in enumerate(cmds, 1):
        cl.submit(n, prompt, {}, profile="gpu-only", max_new=512, prefix_len=len(pre))
        turns = [ids("<tool_call>\n<function=bash>\n<parameter=command>\n%s\n</parameter>\n</function>\n</tool_call><|im_end|>" % cmd), ids("Done.<|im_end|>")]
        k, body, t0, hb, t_hb, kinds = 0, None, time.time(), -1, time.time(), []
        while "STATS" not in kinds and time.time() - t0 < 90 and not dead:
            r = eng.lane_req(lane)
            if r is not None and r["type"] != 2 and k < 2:
                if r["type"] == 3:
                    body = tok.decode(r["tokens"]).split("<|im_start|>tool\n", 1)[-1].rsplit("\n<|im_end|>", 1)[0].strip()
                eng.emit(lane, r["req_id"], turns[k], 1 | 2 | 32)
                k += 1
            kinds += [e["kind"] for e in cl.events() if e["task"] == n]
            b = cl.r.g64("heartbeat")                  # the dispatcher's: it stops when the GPU faulted
            if b != hb:
                hb, t_hb = b, time.time()
            dead = time.time() - t_hb > 5
            time.sleep(0.001)
        ok = not dead and body is not None and (body == "42" if name == "ok" else "crashed" not in body)
        if name.startswith(("bytecode", "gc_", "read_")):
            ok = ok and "Segmentation fault" in (body or "")
        if not ok:
            bad.append(name if name != "ok" else "after " + cmds[n - 2][0])
        if (name != "ok" and "again" not in name) or not ok:
            print("%s %-17s %5.1f s  %s" % ("PASS" if ok else "FAIL", name, time.time() - t0,
                                           "THE GPU FAULTED: agentd is dead" if dead else (body or "")[-170:].replace("\n", " | ")), flush=True)
        if dead:
            break
    print("RESULT:", "PASS" if not bad else "FAIL " + ", ".join(bad))
    sys.stdout.flush()
    for p in (eng.path, "/dev/shm/" + shm):
        os.unlink(p)
    if not dead:
        cl.r.stop()
        L.pyvm_stop()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
