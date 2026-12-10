import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout

from pkgres.cli import main

INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "index.json")


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(["--index", INDEX] + list(argv))
    return rc, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(run("versions", "tls"), (0, "1.2.0\n1.1.0\n1.0.0\n", ""))

    def test_deps(self):
        self.assertEqual(run("deps", "cli", "1.1.0"), (0, "log<1.2\ncolor\n", ""))

    def test_unknown(self):
        self.assertEqual(run("versions", "term"), (1, "", "error: unknown package 'term'\n"))


if __name__ == "__main__":
    unittest.main()
