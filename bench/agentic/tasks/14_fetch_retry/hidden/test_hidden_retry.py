import contextlib
import io
import unittest

from webfetch import Client, PermanentError, Response, TransientError
from webfetch.cli import main


class Fake:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, url, timeout):
        self.calls.append((url, timeout))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return Response(step, "body-%d" % len(self.calls))


class Sleeps(list):
    def __call__(self, s):
        self.append(s)


class HiddenRetry(unittest.TestCase):
    def test_default_no_retry(self):
        t, s = Fake([503, 200]), Sleeps()
        with self.assertRaises(TransientError):
            Client(t, sleep=s).get("http://h/x")
        self.assertEqual((len(t.calls), s), (1, []))

    def test_recovers(self):
        t, s = Fake([503, 502, 200]), Sleeps()
        self.assertEqual(Client(t, retries=3, sleep=s, timeout=4).get("http://h/x"), "body-3")
        self.assertEqual(t.calls, [("http://h/x", 4)] * 3)
        self.assertEqual(s, [0.5, 1.0])

    def test_exhausted_raises_last(self):
        t, s = Fake([500, 502, 504]), Sleeps()
        with self.assertRaises(TransientError) as cm:
            Client(t, base_url="http://h", retries=2, sleep=s).get("/y")
        self.assertEqual(str(cm.exception), "HTTP 504 for http://h/y")
        self.assertEqual((len(t.calls), s), (3, [0.5, 1.0]))

    def test_permanent_not_retried(self):
        t, s = Fake([404, 200]), Sleeps()
        with self.assertRaises(PermanentError):
            Client(t, retries=5, sleep=s).get("http://h/x")
        self.assertEqual((len(t.calls), s), (1, []))

    def test_mixed(self):
        t, s = Fake([ConnectionResetError("reset"), 429, 403, 200]), Sleeps()
        with self.assertRaises(PermanentError) as cm:
            Client(t, retries=5, backoff=0.25, sleep=s).get("http://h/x")
        self.assertEqual(str(cm.exception), "HTTP 403 for http://h/x")
        self.assertEqual(s, [0.25, 0.5])

    def test_backoff_growth(self):
        t, s = Fake([500, 500, 500, 500, 200]), Sleeps()
        self.assertEqual(Client(t, retries=4, backoff=0.1, sleep=s).get("http://h/x"), "body-5")
        self.assertEqual(len(s), 4)
        for got, want in zip(s, [0.1, 0.2, 0.4, 0.8]):
            self.assertAlmostEqual(got, want)

    def test_oserror_exhausted(self):
        t, s = Fake([TimeoutError("t1"), TimeoutError("t2")]), Sleeps()
        with self.assertRaises(TransientError) as cm:
            Client(t, retries=1, sleep=s).get("http://h/x")
        self.assertIn("t2", str(cm.exception))
        self.assertEqual(s, [0.5])

    def test_validation(self):
        with self.assertRaises(ValueError) as cm:
            Client(Fake([]), retries=-1)
        self.assertEqual(str(cm.exception), "retries must be >= 0")
        with self.assertRaises(ValueError) as cm:
            Client(Fake([]), backoff=-0.5)
        self.assertEqual(str(cm.exception), "backoff must be >= 0")
        Client(Fake([]), retries=0, backoff=0)


def run(argv, transport):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv, transport=transport)
    return code, out.getvalue(), err.getvalue()


class HiddenCli(unittest.TestCase):
    def test_cli_retries(self):
        t = Fake([503, 500, 200])
        self.assertEqual(run(["--retries", "2", "--backoff", "0", "http://h/x"], t), (0, "body-3", ""))

    def test_cli_retries_exhausted(self):
        t = Fake([503, 502, 200])
        code, out, err = run(["http://h/x", "--retries", "1", "--backoff", "0"], t)
        self.assertEqual((code, out, err), (1, "", "webfetch: HTTP 502 for http://h/x\n"))
        self.assertEqual(len(t.calls), 2)

    def test_cli_default_no_retry(self):
        t = Fake([503, 200])
        code, _, err = run(["http://h/x"], t)
        self.assertEqual((code, len(t.calls)), (1, 1))


if __name__ == "__main__":
    unittest.main()
