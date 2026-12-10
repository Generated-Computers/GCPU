"""Hidden behaviour tests for the new LK006 todo-owner rule (API, registry and CLI)."""
import os
import subprocess
import sys
import tempfile
import shutil
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lintkit import lint_text, registry  # noqa: E402

T, F = "TODO without owner", "FIXME without owner"
CASES = [
    ("x = 1  # TODO: fix\n", [(1, 10, T)]),
    ("# TODO(alice): ok\n", []),
    ("# FIXME(bob-2_x) ok\n", []),
    ("# TODO(a)\n# TODO(z9-_)\n", []),
    ("# TODO alice\n", [(1, 3, T)]),
    ("# TODO()\n", [(1, 3, T)]),
    ("# TODO(Alice)\n", [(1, 3, T)]),
    ("# TODO (alice)\n", [(1, 3, T)]),
    ("# TODO(alice\n", [(1, 3, T)]),
    ("# TODO(9lives) and TODO(_x)\n", [(1, 3, T), (1, 20, T)]),
    ("# todo: lower, Todo, ToDo, fixme\n", []),
    ("TODOS MYTODO TODO_LATER FIXMES XFIXME 2TODO FIXME2\n", []),
    ("FIXME at start\n", [(1, 1, F)]),
    ("a TODO b FIXME(x) c FIXME d\n", [(1, 3, T), (1, 21, F)]),
    ("TODO-list\n", [(1, 1, T)]),
    ("\tTODO\n", [(1, 2, T)]),
    ("ok\n\n  FIXME: x\nfine\n  TODO\n", [(3, 3, F), (5, 3, T)]),
    ("TODO(alice)TODO\n", [(1, 12, T)]),
    ("FIXME(bob): see TODO(carol) and TODO.\n", [(1, 33, T)]),
    ("# (TODO) [FIXME]\n", [(1, 4, T), (1, 11, F)]),
]


class LK006Api(unittest.TestCase):
    def test_registered(self):
        cls = registry.get("LK006")
        self.assertEqual(cls.name, "todo-owner")
        self.assertTrue(cls.summary)
        self.assertEqual([r.code for r in registry.all_rules()][-1], "LK006")

    def test_cases(self):
        for text, expected in CASES:
            got = [(f.line, f.col, f.message) for f in lint_text(text, select=["LK006"])]
            self.assertEqual(got, expected, repr(text))

    def test_all_rules_include_lk006_sorted(self):
        found = lint_text("\tTODO: x \n", path="p")
        self.assertEqual([(f.col, f.code) for f in found], [(1, "LK002"), (2, "LK006"), (9, "LK001")])

    def test_other_rules_unaffected(self):
        self.assertEqual([f.code for f in lint_text("# TODO(ann): x\n")], [])


class LK006Cli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def cli(self, *argv):
        r = subprocess.run([sys.executable, "-m", "lintkit"] + list(argv), cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        return r.returncode, r.stdout

    def test_select(self):
        p = os.path.join(self.dir, "notes.py")
        with open(p, "w") as f:
            f.write("def f():  \n    # TODO: speed up\n    return 1  # FIXME(dana) ok\n# FIXME later\n")
        rc, out = self.cli("--select", "LK006", p)
        self.assertEqual(rc, 1)
        self.assertEqual(out.splitlines(), ["%s:2:7: LK006 TODO without owner" % p,
                                            "%s:4:3: LK006 FIXME without owner" % p])
        rc, out = self.cli("--select", "lk001,LK006", p)
        self.assertEqual(out.splitlines()[0], "%s:1:9: LK001 trailing whitespace" % p)
        self.assertEqual(len(out.splitlines()), 3)

    def test_clean(self):
        p = os.path.join(self.dir, "ok.txt")
        with open(p, "w") as f:
            f.write("TODO(eve): nothing to see\n")
        self.assertEqual(self.cli("--select", "LK006", p), (0, ""))

    def test_list_rules(self):
        rc, out = self.cli("--list-rules")
        self.assertEqual(rc, 0)
        lines = out.splitlines()
        self.assertEqual(lines[-1], "LK006 todo-owner: %s" % registry.get("LK006").summary)
        self.assertEqual([l.split()[0] for l in lines], ["LK001", "LK002", "LK003", "LK005", "LK006"])
