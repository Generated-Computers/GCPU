import unittest

from retrying import Backoff, RetryError, RetryPolicy, call_with_retry, retry


class Flaky(object):
    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0
        self.raised = []

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.errors:
            exc = self.errors.pop(0)
            self.raised.append(exc)
            raise exc
        return "ok"


class HiddenBackoff(unittest.TestCase):
    def test_default_schedule(self):
        self.assertEqual(Backoff().delays(5), [0.5, 1.0, 2.0, 4.0, 8.0])
        self.assertEqual(Backoff().delay(1), 0.5)

    def test_custom_schedule(self):
        self.assertEqual(Backoff(base=1, factor=3, max_delay=10).delays(4), [1, 3, 9, 10])
        self.assertEqual(Backoff(base=2, factor=1).delays(3), [2, 2, 2])
        self.assertEqual(Backoff(base=0.5, factor=2, max_delay=30).delay(10), 30)


class HiddenRunner(unittest.TestCase):
    def test_all_attempts_fail(self):
        sleeps, hooks = [], []
        errs = [ConnectionError("a"), ConnectionError("b"), ConnectionError("c")]
        fn = Flaky(*errs)
        with self.assertRaises(RetryError) as cm:
            call_with_retry(fn, RetryPolicy(max_attempts=3), sleep=sleeps.append,
                            on_retry=lambda n, e, d: hooks.append((n, e, d)))
        self.assertEqual(fn.calls, 3)
        self.assertEqual(sleeps, [0.5, 1.0])
        self.assertEqual(hooks, [(1, errs[0], 0.5), (2, errs[1], 1.0)])
        self.assertEqual(cm.exception.attempts, 3)
        self.assertIs(cm.exception.last_exception, errs[2])
        self.assertIs(cm.exception.__cause__, errs[2])

    def test_success_after_retries(self):
        sleeps = []
        fn = Flaky(TimeoutError(), TimeoutError())
        policy = RetryPolicy(max_attempts=5, backoff=Backoff(base=1, factor=3, max_delay=100))
        self.assertEqual(call_with_retry(fn, policy, sleep=sleeps.append), "ok")
        self.assertEqual((fn.calls, sleeps), (3, [1, 3]))

    def test_single_attempt(self):
        sleeps = []
        fn = Flaky(OSError("x"))
        with self.assertRaises(RetryError) as cm:
            call_with_retry(fn, RetryPolicy(max_attempts=1), sleep=sleeps.append)
        self.assertEqual((fn.calls, sleeps, cm.exception.attempts), (1, [], 1))

    def test_non_retryable_propagates(self):
        sleeps = []
        fn = Flaky(ConnectionError(), KeyError("k"))
        with self.assertRaises(KeyError):
            call_with_retry(fn, RetryPolicy(max_attempts=5, retry_on=ConnectionError), sleep=sleeps.append)
        self.assertEqual((fn.calls, sleeps), (2, [0.5]))

    def test_policy_retry_on_list(self):
        sleeps = []
        fn = Flaky(ConnectionError(), TimeoutError())
        policy = RetryPolicy(max_attempts=3, retry_on=[ConnectionError, TimeoutError])
        self.assertEqual(call_with_retry(fn, policy, sleep=sleeps.append), "ok")
        self.assertEqual(sleeps, [0.5, 1.0])
        fn = Flaky(ValueError())
        with self.assertRaises(ValueError):
            call_with_retry(fn, policy, sleep=sleeps.append)


class HiddenDecorator(unittest.TestCase):
    def test_list_retry_on(self):
        sleeps = []
        fn = Flaky(ConnectionError(), TimeoutError())

        @retry(max_attempts=4, retry_on=[ConnectionError, TimeoutError], sleep=sleeps.append)
        def call(x):
            return fn(x)

        self.assertEqual(call(1), "ok")
        self.assertEqual((fn.calls, sleeps), (3, [0.5, 1.0]))

        bad = Flaky(ValueError("no"))

        @retry(max_attempts=4, retry_on=[ConnectionError, TimeoutError], sleep=sleeps.append)
        def call2():
            return bad()

        with self.assertRaises(ValueError):
            call2()
        self.assertEqual(bad.calls, 1)
        self.assertEqual(sleeps, [0.5, 1.0])

    def test_single_class_and_give_up(self):
        sleeps = []
        fn = Flaky(*[OSError("e%d" % i) for i in range(5)])

        @retry(max_attempts=3, retry_on=OSError, base=2, factor=2, max_delay=3, sleep=sleeps.append)
        def call():
            return fn()

        with self.assertRaises(RetryError) as cm:
            call()
        self.assertEqual(fn.calls, 3)
        self.assertEqual(sleeps, [2, 3])
        self.assertIs(cm.exception.last_exception, fn.raised[-1])


if __name__ == "__main__":
    unittest.main()
