import unittest

from cachekit import LRUCache, lru_cached


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class HiddenTTL(unittest.TestCase):
    def setUp(self):
        self.clk = Clock()

    def test_expires_at_ttl(self):
        c = LRUCache(4, ttl=10, clock=self.clk)
        c.put("a", 1)
        self.clk.t = 109.9
        self.assertEqual(c.get("a"), 1)
        self.clk.t = 110.0
        self.assertEqual(c.get("a", "gone"), "gone")
        self.assertEqual(c.stats(), {"hits": 1, "misses": 1, "evictions": 0, "expirations": 1, "size": 0})

    def test_put_refreshes_get_does_not(self):
        c = LRUCache(4, ttl=10, clock=self.clk)
        c.put("a", 1)
        c.put("b", 2)
        self.clk.t = 105
        c.put("a", 11)
        self.assertEqual(c.get("b"), 2)
        self.clk.t = 112
        self.assertEqual(c.get("a"), 11)
        self.assertIsNone(c.get("b"))
        self.clk.t = 115
        self.assertIsNone(c.get("a"))
        self.assertEqual(c.stats()["expirations"], 2)

    def test_contains_len_keys(self):
        c = LRUCache(4, ttl=10, clock=self.clk)
        c.put("a", 1)
        self.clk.t = 105
        c.put("b", 2)
        self.clk.t = 111
        self.assertEqual(c.stats(), {"hits": 0, "misses": 0, "evictions": 0, "expirations": 1, "size": 1})
        self.assertNotIn("a", c)
        self.assertIn("b", c)
        self.assertEqual(len(c), 1)
        self.assertEqual(c.keys(), ["b"])
        self.clk.t = 115
        self.assertEqual(len(c), 0)
        self.assertEqual(c.keys(), [])
        self.assertEqual(c.stats()["expirations"], 2)

    def test_expired_freed_before_eviction(self):
        c = LRUCache(2, ttl=10, clock=self.clk)
        c.put("a", 1)
        self.clk.t = 105
        c.put("b", 2)
        self.clk.t = 111
        c.put("c", 3)
        self.assertEqual(c.keys(), ["b", "c"])
        self.assertEqual((c.stats()["evictions"], c.stats()["expirations"]), (0, 1))
        c.put("d", 4)
        self.assertEqual(c.keys(), ["c", "d"])
        self.assertEqual((c.stats()["evictions"], c.stats()["expirations"]), (1, 1))

    def test_lru_order_kept_with_ttl(self):
        c = LRUCache(2, ttl=100, clock=self.clk)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")
        c.put("c", 3)
        self.assertEqual(c.keys(), ["a", "c"])

    def test_invalidate(self):
        c = LRUCache(4, ttl=10, clock=self.clk)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")
        self.assertTrue(c.invalidate("a"))
        self.assertFalse(c.invalidate("a"))
        self.assertFalse(c.invalidate("zzz"))
        self.assertNotIn("a", c)
        self.clk.t = 120
        self.assertFalse(c.invalidate("b"))
        s = c.stats()
        self.assertEqual((s["hits"], s["misses"], s["evictions"], s["size"]), (1, 0, 0, 0))

    def test_invalidate_without_ttl(self):
        c = LRUCache(2)
        c.put(1, "x")
        self.assertTrue(c.invalidate(1))
        self.assertEqual(c.stats(), {"hits": 0, "misses": 0, "evictions": 0, "expirations": 0, "size": 0})

    def test_no_ttl_never_expires(self):
        c = LRUCache(2, clock=self.clk)
        c.put("a", 1)
        self.clk.t = 1e12
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.stats()["expirations"], 0)

    def test_ttl_validation(self):
        for bad in (0, -1, -0.5):
            with self.assertRaises(ValueError) as cm:
                LRUCache(2, ttl=bad)
            self.assertEqual(str(cm.exception), "ttl must be > 0")
        c = LRUCache(2, ttl=60)
        c.put("k", "v")
        self.assertEqual(c.get("k"), "v")


class HiddenDecorator(unittest.TestCase):
    def test_ttl_and_invalidate(self):
        clk = Clock(0)
        calls = []

        @lru_cached(capacity=8, ttl=5, clock=clk)
        def f(x, scale=1):
            calls.append((x, scale))
            return x * scale

        self.assertEqual(f(2), 2)
        self.assertEqual(f(2, scale=3), 6)
        clk.t = 4
        self.assertEqual(f(2), 2)
        self.assertEqual(len(calls), 2)
        clk.t = 5
        self.assertEqual(f(2), 2)
        self.assertEqual(len(calls), 3)
        self.assertTrue(f.cache_invalidate(2))
        self.assertFalse(f.cache_invalidate(2))
        self.assertEqual(f(2), 2)
        self.assertEqual(len(calls), 4)
        self.assertFalse(f.cache_invalidate(9))
        clk.t = 6
        self.assertTrue(f.cache_invalidate(2))
        self.assertFalse(f.cache_invalidate(2, scale=3))  # expired at t=5
        self.assertEqual(f(2, scale=3), 6)
        self.assertTrue(f.cache_invalidate(2, scale=3))
        self.assertEqual(f.cache.stats()["expirations"], 2)

    def test_defaults(self):
        @lru_cached()
        def g(x):
            return x + 1
        g(1)
        g(1)
        self.assertEqual(g.cache.stats(), {"hits": 1, "misses": 1, "evictions": 0, "expirations": 0, "size": 1})
        self.assertTrue(g.cache_invalidate(1))


if __name__ == "__main__":
    unittest.main()
