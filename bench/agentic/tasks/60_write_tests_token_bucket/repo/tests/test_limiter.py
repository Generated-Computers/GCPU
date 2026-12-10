import unittest

from clock import FakeClock
from throttle import KeyedLimiter


class TestKeyedLimiter(unittest.TestCase):
    def test_keys_are_independent(self):
        clock = FakeClock()
        lim = KeyedLimiter(rate=1, capacity=2, clock=clock)
        self.assertEqual([lim.allow("a") for _ in range(3)], [True, True, False])
        self.assertTrue(lim.allow("b"))
        self.assertEqual(len(lim), 2)

    def test_retry_after(self):
        clock = FakeClock()
        lim = KeyedLimiter(rate=0.5, capacity=1, clock=clock)
        self.assertEqual(lim.retry_after("a"), 0)
        lim.allow("a")
        self.assertEqual(lim.retry_after("a"), 2)
        clock.advance(1.5)
        self.assertEqual(lim.retry_after("a"), 1)

    def test_max_keys(self):
        lim = KeyedLimiter(rate=1, capacity=1, clock=FakeClock(), max_keys=2)
        lim.allow("a")
        lim.allow("b")
        lim.allow("a")      # 'a' denied, but now most recently used
        lim.allow("c")      # forgets 'b'
        self.assertEqual(len(lim), 2)
        self.assertTrue(lim.allow("b"))


if __name__ == "__main__":
    unittest.main()
