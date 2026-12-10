import unittest

from clock import FakeClock
from throttle import TokenBucket


class TestTokenBucket(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock(100.0)

    def bucket(self, rate=2, capacity=4):
        return TokenBucket(rate, capacity, clock=self.clock)

    def test_bad_arguments(self):
        for rate, cap in [(0, 1), (-1, 1), (1, 0), (1, -2)]:
            with self.assertRaises(ValueError):
                TokenBucket(rate, cap, clock=self.clock)

    def test_starts_full(self):
        b = self.bucket(rate=1, capacity=3)
        self.assertEqual(b.tokens, 3)
        self.assertEqual([b.allow() for _ in range(4)], [True, True, True, False])

    def test_refill_rate(self):
        b = self.bucket(rate=2, capacity=4)
        for _ in range(4):
            self.assertTrue(b.allow())
        self.assertFalse(b.allow())
        self.clock.advance(0.25)
        self.assertEqual(b.tokens, 0.5)
        self.assertFalse(b.allow())
        self.clock.advance(0.25)
        self.assertTrue(b.allow())
        self.assertFalse(b.allow())

    def test_refill_capped(self):
        b = self.bucket(rate=2, capacity=4)
        b.allow()
        self.clock.advance(1000)
        self.assertEqual(b.tokens, 4)
        self.assertEqual([b.allow() for _ in range(5)], [True, True, True, True, False])

    def test_exact_cost_is_enough(self):
        b = self.bucket(rate=1, capacity=3)
        self.assertTrue(b.allow(3))
        self.assertEqual(b.tokens, 0)
        self.clock.advance(2)
        self.assertTrue(b.allow(2))
        self.assertEqual(b.tokens, 0)

    def test_failed_allow_takes_nothing(self):
        b = self.bucket(rate=1, capacity=3)
        self.assertTrue(b.allow(2))
        self.assertFalse(b.allow(2))
        self.assertEqual(b.tokens, 1)
        self.assertTrue(b.allow(1))

    def test_bad_cost(self):
        b = self.bucket(rate=1, capacity=3)
        for cost in (0, -1, 4, 3.5):
            with self.assertRaises(ValueError):
                b.allow(cost)
            with self.assertRaises(ValueError):
                b.wait_time(cost)
        self.assertEqual(b.tokens, 3)

    def test_wait_time(self):
        b = self.bucket(rate=2, capacity=4)
        self.assertEqual(b.wait_time(), 0.0)
        self.assertEqual(b.wait_time(4), 0.0)
        self.assertEqual(b.tokens, 4)
        self.assertTrue(b.allow(4))
        self.assertEqual(b.wait_time(), 0.5)
        self.assertEqual(b.wait_time(3), 1.5)
        self.clock.advance(0.5)
        self.assertEqual(b.wait_time(), 0.0)
        self.assertTrue(b.allow())

    def test_wait_time_takes_nothing(self):
        b = self.bucket(rate=1, capacity=2)
        b.allow()
        b.wait_time(1)
        b.wait_time(2)
        self.assertEqual(b.tokens, 1)

    def test_clock_backwards(self):
        b = self.bucket(rate=1, capacity=5)
        b.allow(4)
        self.clock.set(90.0)
        self.assertEqual(b.tokens, 1)
        self.assertTrue(b.allow())
        self.assertFalse(b.allow())
        self.clock.set(100.0)
        self.assertEqual(b.tokens, 0)
        self.clock.set(102.0)
        self.assertEqual(b.tokens, 2)


if __name__ == "__main__":
    unittest.main()
