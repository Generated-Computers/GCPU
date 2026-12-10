import unittest

from fetchkit.retry import with_retry


def flaky(failures, exc=IOError, value="ok"):
    state = {"n": 0}

    def f():
        state["n"] += 1
        if state["n"] <= failures:
            raise exc("boom %d" % state["n"])
        return value

    return f


class TestRetry(unittest.TestCase):
    def test_succeeds_after_failures(self):
        sleeps = []
        self.assertEqual(with_retry(flaky(2), 3, 0.25, sleep=sleeps.append), "ok")
        self.assertEqual(sleeps, [0.25, 0.25])

    def test_gives_up(self):
        sleeps = []
        with self.assertRaises(IOError):
            with_retry(flaky(5), 3, 0, sleep=sleeps.append)
        self.assertEqual(sleeps, [0, 0])

    def test_custom_exceptions(self):
        sleeps = []
        self.assertEqual(with_retry(flaky(1, KeyError), 2, 0, (KeyError,), sleeps.append), "ok")
        with self.assertRaises(KeyError):
            with_retry(flaky(1, KeyError), 3, 0, sleep=sleeps.append)

    def test_bad_attempts(self):
        with self.assertRaises(ValueError):
            with_retry(flaky(0), 0)


if __name__ == "__main__":
    unittest.main()
