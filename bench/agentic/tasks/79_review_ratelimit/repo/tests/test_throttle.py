import unittest

from throttle import RateLimited, TokenBucket, bucket_for, parse_rate, rate_limited


class BucketTest(unittest.TestCase):
    def test_starts_full(self):
        b = TokenBucket(rate=1, capacity=3)
        self.assertTrue(b.try_acquire(3))
        self.assertFalse(b.try_acquire())

    def test_bucket_for(self):
        b = bucket_for("5/s")
        self.assertEqual(b.rate, 5.0)
        self.assertEqual(b.capacity, 5)


class ParseTest(unittest.TestCase):
    def test_per_second(self):
        self.assertEqual(parse_rate("10/s"), 10.0)
        self.assertEqual(parse_rate(" 2.5 / s "), 2.5)


class DecoratorTest(unittest.TestCase):
    def test_limits_and_exempts(self):
        calls = []

        @rate_limited(TokenBucket(rate=0.001, capacity=1), exempt=["admin"])
        def handle(client):
            calls.append(client)
            return client

        self.assertEqual(handle("alice"), "alice")
        with self.assertRaises(RateLimited):
            handle("bob")
        self.assertEqual(handle("admin"), "admin")
        self.assertEqual(handle("__health__"), "__health__")
        self.assertEqual(calls, ["alice", "admin", "__health__"])


if __name__ == "__main__":
    unittest.main()
