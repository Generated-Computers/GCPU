import unittest

from retrying import Backoff, RetryError, RetryPolicy, call_with_retry, retry


class Flaky(object):
    """Raises the given exceptions in order, then returns 'ok'."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


class TestBackoff(unittest.TestCase):
    def test_capped(self):
        b = Backoff(base=10, factor=10, max_delay=50)
        self.assertEqual(b.delay(5), 50)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Backoff(factor=0.5)
        with self.assertRaises(ValueError):
            RetryPolicy(max_attempts=0)


class TestRunner(unittest.TestCase):
    def test_immediate_success(self):
        sleeps = []
        fn = Flaky()
        self.assertEqual(call_with_retry(fn, RetryPolicy(), sleep=sleeps.append), "ok")
        self.assertEqual((fn.calls, sleeps), (1, []))

    def test_args_passed(self):
        got = call_with_retry(lambda a, b=0: a + b, args=(1,), kwargs={"b": 2}, sleep=lambda s: None)
        self.assertEqual(got, 3)

    def test_gives_up(self):
        fn = Flaky(*[ConnectionError("down")] * 10)
        with self.assertRaises(RetryError):
            call_with_retry(fn, RetryPolicy(max_attempts=4), sleep=lambda s: None)
        self.assertEqual(fn.calls, 4)

    def test_decorator_success(self):
        fn = Flaky(OSError("x"))

        @retry(max_attempts=2, sleep=lambda s: None)
        def wrapped():
            return fn()

        self.assertEqual(wrapped(), "ok")
        self.assertEqual(fn.calls, 2)


if __name__ == "__main__":
    unittest.main()
