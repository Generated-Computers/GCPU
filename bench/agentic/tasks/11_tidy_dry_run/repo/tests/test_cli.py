import contextlib
import io
import os
import tempfile
import unittest

from helpers import SAMPLE, make_tree
from tidy.cli import main


def run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        make_tree(self.root, SAMPLE)

    def tearDown(self):
        self._tmp.cleanup()

    def test_remove_defaults(self):
        code, out = run([self.root])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [
            "removed build", "removed main.pyc", "removed notes.txt~", "removed pkg/__pycache__",
            "removed pkg/util.pyc", "removed src/fast.o", "6 item(s) removed"])
        self.assertFalse(os.path.exists(os.path.join(self.root, "main.pyc")))

    def test_quiet_pattern(self):
        code, out = run([self.root, "-q", "-p", "*.pyc"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "4 item(s) removed\n")
        self.assertTrue(os.path.exists(os.path.join(self.root, "src", "fast.o")))

    def test_not_a_directory(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code, out = run([os.path.join(self.root, "main.py")])
        self.assertEqual(code, 2)
        self.assertIn("not a directory", err.getvalue())


if __name__ == "__main__":
    unittest.main()
