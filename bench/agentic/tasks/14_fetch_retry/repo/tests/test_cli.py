import contextlib
import io
import os
import tempfile
import unittest

from fakes import FakeTransport
from webfetch.cli import main


def run(argv, transport):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv, transport=transport)
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def test_print(self):
        t = FakeTransport([200])
        self.assertEqual(run(["http://h/x", "--timeout", "2.5"], t), (0, "ok-1", ""))
        self.assertEqual(t.calls, [("http://h/x", 2.5)])

    def test_output_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "body.txt")
            code, out, _ = run(["http://h/x", "-o", p], FakeTransport([200]))
            self.assertEqual((code, out), (0, ""))
            self.assertEqual(open(p).read(), "ok-1")

    def test_failure(self):
        code, out, err = run(["http://h/x"], FakeTransport([503]))
        self.assertEqual(code, 1)
        self.assertEqual(err, "webfetch: HTTP 503 for http://h/x\n")


if __name__ == "__main__":
    unittest.main()
