import unittest

from cachekit import lru_cached


class TestDecorator(unittest.TestCase):
    def test_memoizes(self):
        calls = []

        @lru_cached(capacity=2)
        def f(x, y=0):
            calls.append((x, y))
            return x + y

        self.assertEqual(f(1), 1)
        self.assertEqual(f(1), 1)
        self.assertEqual(f(1, y=2), 3)
        self.assertEqual(f(1, y=2), 3)
        self.assertEqual(calls, [(1, 0), (1, 2)])
        self.assertEqual(f.__name__, "f")
        self.assertEqual(f.cache.stats()["hits"], 2)

    def test_clear(self):
        calls = []

        @lru_cached()
        def g(x):
            calls.append(x)
            return -x

        g(3)
        g.cache_clear()
        g(3)
        self.assertEqual(calls, [3, 3])


if __name__ == "__main__":
    unittest.main()
