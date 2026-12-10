import contextlib
import io
import os
import tempfile
import unittest

from textpipe.cli import main


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "in.txt")
        with open(self.path, "w") as f:
            f.write("Hello  \nWorld\n")

    def tearDown(self):
        self._tmp.cleanup()

    def test_file(self):
        self.assertEqual(run_cli(["-t", "strip", "-t", "upper", self.path]), (0, "HELLO\nWORLD\n", ""))

    def test_list(self):
        code, out, _ = run_cli(["--list"])
        self.assertEqual(code, 0)
        self.assertIn("replace", out.splitlines())

    def test_error(self):
        code, out, err = run_cli(["-t", "bogus", self.path])
        self.assertEqual((code, out, err), (2, "", "textpipe: unknown transform: bogus\n"))


if __name__ == "__main__":
    unittest.main()
