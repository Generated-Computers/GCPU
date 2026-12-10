import contextlib
import inspect
import io
import logging
import unittest
from unittest import mock

from throttle import RateLimited, TokenBucket, bucket_for, parse_rate, rate_limited


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class Comment1Clock(unittest.TestCase):
    def test_injected_clock(self):
        clk = FakeClock()
        b = TokenBucket(2, 4, clock=clk)
        self.assertEqual([b.try_acquire() for _ in range(5)], [True, True, True, True, False])
        clk.t += 0.5
        self.assertTrue(b.try_acquire())
        self.assertFalse(b.try_acquire())
        clk.t += 1.25
        self.assertAlmostEqual(b.available(), 2.5)
        clk.t += 100
        self.assertAlmostEqual(b.available(), 4.0)
        self.assertTrue(b.try_acquire(4))

    def test_default_clock_is_not_wall_time(self):
        with mock.patch("time.time", side_effect=AssertionError("time.time() must not be used")):
            b = TokenBucket(1000, 2)
            self.assertTrue(b.try_acquire())
            self.assertGreaterEqual(b.available(), 1.0)


class Comment2Validation(unittest.TestCase):
    def test_rejects(self):
        for rate, cap in [(0, 1), (-1, 5), (0.0, 3), (1, 0), (1, -2), (5, 0.5)]:
            with self.assertRaises(ValueError, msg="rate=%r capacity=%r" % (rate, cap)):
                TokenBucket(rate, cap)

    def test_accepts(self):
        TokenBucket(0.01, 1)
        TokenBucket(100, 1000, clock=FakeClock())


class Comment3ParseRate(unittest.TestCase):
    def test_units(self):
        cases = {"10/s": 10.0, "10/sec": 10.0, "10/second": 10.0, "10/SECOND": 10.0, "30/m": 0.5, "30/min": 0.5,
                 "30/minute": 0.5, "30/Min": 0.5, "7200/h": 2.0, "7200/hour": 2.0, "7200/HOUR": 2.0,
                 " 90 / min ": 1.5, "2.5/s": 2.5, "1.5 /h": 1.5 / 3600}
        for text, want in cases.items():
            self.assertAlmostEqual(parse_rate(text), want, msg=text)
            self.assertIsInstance(parse_rate(text), float)
        self.assertEqual(bucket_for("120/min").rate, 2.0)

    def test_errors_mention_input(self):
        for text in ["10/d", "10/day", "10/ms", "abc", "10", "/s", "10/", "ten/s", "10/s/s"]:
            with self.assertRaises(ValueError, msg=text) as cm:
                parse_rate(text)
            self.assertIn(text, str(cm.exception))


class Comment4MutableDefault(unittest.TestCase):
    def test_default_is_none(self):
        self.assertIsNone(inspect.signature(rate_limited).parameters["exempt"].default)

    def test_callers_list_untouched_and_health_exempt(self):
        mine = ["admin"]
        f = rate_limited(TokenBucket(0.001, 1, clock=FakeClock()), exempt=mine)(lambda who: who)
        g = rate_limited(TokenBucket(0.001, 1, clock=FakeClock()))(lambda who: who)
        h = rate_limited(TokenBucket(0.001, 1, clock=FakeClock()), exempt=("svc",))(lambda who: who)
        self.assertEqual(mine, ["admin"])
        for fn in (f, g, h):
            fn("first")
            self.assertEqual(fn("__health__"), "__health__")
        self.assertEqual(f("admin"), "admin")
        self.assertEqual(h("svc"), "svc")
        for fn, who in [(g, "admin"), (h, "admin"), (f, "svc")]:
            with self.assertRaises(RateLimited):
                fn(who)
        self.assertEqual(mine, ["admin"])


class Comment5Logging(unittest.TestCase):
    def test_logs_instead_of_print(self):
        @rate_limited(TokenBucket(0.001, 1, clock=FakeClock()))
        def handle(client):
            return client

        handle("a")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertLogs("throttle", "WARNING") as cm:
            with self.assertRaises(RateLimited):
                handle("b")
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(len(cm.records), 1)
        self.assertEqual(cm.records[0].levelno, logging.WARNING)
        self.assertEqual(cm.records[0].getMessage(), "rate limit exceeded for handle")


if __name__ == "__main__":
    unittest.main()
