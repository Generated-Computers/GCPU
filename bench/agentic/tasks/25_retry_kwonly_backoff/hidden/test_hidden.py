import ast
import inspect
import os
import re
import time
import unittest

from fetchkit import Client, check_all, mirror_all, upload
from fetchkit.retry import with_retry

P = inspect.Parameter


def flaky(failures, exc=IOError, value="ok"):
    state = {"n": 0}

    def f(*args):
        state["n"] += 1
        if state["n"] <= failures:
            raise exc("boom %d" % state["n"])
        return value

    return f


def positional_calls(tree):
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else None
            if name == "with_retry" and (len(node.args) > 2 or any(isinstance(a, ast.Starred) for a in node.args)):
                bad.append(node.lineno)
    return bad


class Hidden(unittest.TestCase):
    def test_signature(self):
        params = list(inspect.signature(with_retry).parameters.values())
        got = [(p.name, p.kind) for p in params]
        self.assertEqual(got, [("func", P.POSITIONAL_OR_KEYWORD), ("attempts", P.POSITIONAL_OR_KEYWORD),
                               ("delay", P.KEYWORD_ONLY), ("exceptions", P.KEYWORD_ONLY),
                               ("backoff", P.KEYWORD_ONLY), ("sleep", P.KEYWORD_ONLY)])
        d = {p.name: p.default for p in params}
        self.assertIs(d["func"], P.empty)
        self.assertEqual(d["attempts"], 3)
        self.assertEqual(d["delay"], 0.5)
        self.assertEqual(d["exceptions"], (IOError,))
        self.assertEqual(d["backoff"], 1.0)
        self.assertIs(d["sleep"], time.sleep)
        with self.assertRaises(TypeError):
            with_retry(flaky(0), 3, 0.1)

    def test_backoff(self):
        sleeps = []
        with self.assertRaises(IOError):
            with_retry(flaky(9), 4, delay=1, backoff=2, sleep=sleeps.append)
        self.assertEqual(sleeps, [1, 2, 4])
        sleeps = []
        self.assertEqual(with_retry(flaky(2), attempts=5, delay=0.5, backoff=3, sleep=sleeps.append), "ok")
        self.assertEqual(sleeps, [0.5, 1.5])
        sleeps = []
        self.assertEqual(with_retry(flaky(3), 4, delay=0.25, sleep=sleeps.append), "ok")
        self.assertEqual(sleeps, [0.25, 0.25, 0.25])

    def test_other_exceptions_propagate(self):
        sleeps = []
        with self.assertRaises(KeyError):
            with_retry(flaky(1, KeyError), 3, delay=1, sleep=sleeps.append)
        self.assertEqual(sleeps, [])
        self.assertEqual(with_retry(flaky(1, KeyError), 2, exceptions=(KeyError,), delay=0, sleep=sleeps.append), "ok")

    def test_call_sites_keep_their_values(self):
        sleeps = []
        c = Client(flaky(2, TimeoutError, b"hi"), sleep=sleeps.append)
        self.assertEqual(c.get_text("u"), "hi")
        self.assertEqual(sleeps, [0.2, 0.2])

        sleeps, store = [], {}
        self.assertEqual(mirror_all(["a"], flaky(1, ValueError, "A"), store, sleep=sleeps.append), [])
        self.assertEqual((store, sleeps), ({"a": "A"}, [0.05]))

        sleeps = []
        self.assertEqual(upload(b"x", flaky(3, TimeoutError, 7), sleep=sleeps.append), 7)
        self.assertEqual(sleeps, [0.1, 0.1, 0.1])

        sleeps = []
        self.assertEqual(check_all({"db": flaky(1, RuntimeError, True)}, sleep=sleeps.append), {"db": True})
        self.assertEqual(sleeps, [0.0])

    def test_no_positional_tuning_args_anywhere(self):
        for d, dirs, files in os.walk("."):
            dirs[:] = [x for x in dirs if x not in ("__grade__", "__pycache__")]
            for f in files:
                if f.endswith(".py"):
                    path = os.path.join(d, f)
                    with open(path) as fh:
                        bad = positional_calls(ast.parse(fh.read()))
                    self.assertEqual(bad, [], "%s: with_retry called with positional tuning args" % path)
        with open("README.md") as fh:
            readme = fh.read()
        blocks = re.findall(r"```python\n(.*?)```", readme, re.S)
        self.assertTrue(blocks)
        for block in blocks:
            self.assertEqual(positional_calls(ast.parse(block)), [], "README example: " + block)


if __name__ == "__main__":
    unittest.main()
