import contextlib
import io
import os
import tempfile
import unittest

from todo.cli import main


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.f = ["--file", os.path.join(self._tmp.name, "t.json")]

    def tearDown(self):
        self._tmp.cleanup()

    def test_flow(self):
        self.assertEqual(run(self.f + ["list"]), (0, "(no tasks)\n", ""))
        self.assertEqual(run(self.f + ["add", "Buy milk", "--due", "2024-05-03", "--tag", "home", "--tag", "errand"])[1],
                         "added 1\n")
        run(self.f + ["add", "Fix bike", "-p", "1", "--tag", "home"])
        run(self.f + ["done", "2"])
        self.assertEqual(run(self.f + ["list"])[1],
                         "[ ] 1 (p2) Buy milk due:2024-05-03 #home #errand\n[x] 2 (p1) Fix bike #home\n")

    def test_errors(self):
        code, _, err = run(self.f + ["done", "9"])
        self.assertEqual((code, err), (1, "todo: no task 9\n"))


if __name__ == "__main__":
    unittest.main()
