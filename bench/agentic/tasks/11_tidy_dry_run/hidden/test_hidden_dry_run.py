import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest

from tidy.cli import main

SAMPLE = ["main.py", "main.pyc", "notes.txt~", "pkg/__init__.py", "pkg/util.py", "pkg/util.pyc",
          "pkg/__pycache__/util.cpython-38.pyc", "build/lib/pkg/util.py", "src/fast.c", "src/fast.o", "docs/"]


def make_tree(root):
    for rel in SAMPLE:
        p = os.path.join(root, *rel.rstrip("/").split("/"))
        if rel.endswith("/"):
            os.makedirs(p, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("x")


def snapshot(root):
    out = []
    for d, ds, fs in os.walk(root):
        for n in ds + fs:
            out.append(os.path.relpath(os.path.join(d, n), root))
    return sorted(out)


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class HiddenDryRun(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        make_tree(self.root)
        self.before = snapshot(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_dry_run_lists_and_keeps(self):
        code, out = run(["--dry-run", self.root])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [
            "would remove build", "would remove main.pyc", "would remove notes.txt~",
            "would remove pkg/__pycache__", "would remove pkg/util.pyc", "would remove src/fast.o",
            "6 item(s) would be removed"])
        self.assertEqual(snapshot(self.root), self.before)

    def test_short_flag_before_root(self):
        code, out = run(["-n", self.root])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[-1], "6 item(s) would be removed")
        self.assertEqual(snapshot(self.root), self.before)

    def test_dry_run_quiet(self):
        code, out = run([self.root, "-q", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "6 item(s) would be removed\n")
        self.assertEqual(snapshot(self.root), self.before)

    def test_dry_run_custom_patterns(self):
        code, out = run([self.root, "-n", "-p", "*.c", "-d", "docs"])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), ["would remove docs", "would remove src/fast.c",
                                            "2 item(s) would be removed"])
        self.assertEqual(snapshot(self.root), self.before)

    def test_nothing_to_do(self):
        code, out = run(["-n", self.root, "-p", "*.zzz", "-d", "nope"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "0 item(s) would be removed\n")

    def test_real_run_after_dry_run(self):
        run(["-n", self.root])
        code, out = run([self.root])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[-1], "6 item(s) removed")
        self.assertFalse(os.path.exists(os.path.join(self.root, "build")))
        self.assertTrue(os.path.exists(os.path.join(self.root, "pkg", "util.py")))

    def test_module_entry_point(self):
        r = subprocess.run([sys.executable, "-m", "tidy", "--dry-run", self.root], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, cwd=os.getcwd())
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("would remove pkg/util.pyc", r.stdout.splitlines())
        self.assertEqual(snapshot(self.root), self.before)


if __name__ == "__main__":
    unittest.main()
