import io
import os
import unittest
from contextlib import redirect_stdout

from textdiff.cli import main

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


def run(*argv):
    out = io.StringIO()
    with redirect_stdout(out):
        rc = main(list(argv))
    return rc, out.getvalue()


class CliTests(unittest.TestCase):
    def test_diff(self):
        rc, out = run("diff", os.path.join(EX, "greeting_old.txt"), os.path.join(EX, "greeting_new.txt"))
        self.assertEqual(rc, 1)
        self.assertIn("+Hello there,\n", out)
        old = os.path.join(EX, "greeting_old.txt")
        self.assertEqual(run("diff", old, old), (0, ""))

    def test_stat(self):
        self.assertEqual(run("stat", os.path.join(EX, "greeting.patch")), (0, "2 hunks, +3 -2\n"))


if __name__ == "__main__":
    unittest.main()
