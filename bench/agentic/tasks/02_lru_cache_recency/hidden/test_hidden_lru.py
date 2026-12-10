import unittest

from cachekit import LRUCache, memoize


class HiddenLRU(unittest.TestCase):
    def test_get_refreshes_recency(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)
        c.put("c", 3)
        self.assertIn("a", c)
        self.assertNotIn("b", c)
        self.assertEqual(c.keys(), ["a", "c"])
        self.assertEqual(c.evictions, 1)

    def test_get_order_longer(self):
        c = LRUCache(3)
        for k in "abc":
            c.put(k, k.upper())
        c.get("b")
        c.get("a")
        self.assertEqual(c.keys(), ["c", "b", "a"])
        c.put("d", "D")
        self.assertEqual(c.keys(), ["b", "a", "d"])

    def test_update_existing_does_not_evict(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)
        self.assertEqual(len(c), 2)
        self.assertEqual(c.evictions, 0)
        self.assertEqual(c.peek("a"), 10)
        self.assertEqual(c.peek("b"), 2)
        self.assertEqual(c.keys(), ["b", "a"])
        c.put("c", 3)
        self.assertEqual(c.keys(), ["a", "c"])
        self.assertEqual(c.evictions, 1)

    def test_capacity_one_update(self):
        c = LRUCache(1)
        c.put("x", 1)
        c.put("x", 2)
        self.assertEqual(c.get("x"), 2)
        self.assertEqual(c.evictions, 0)

    def test_peek_does_not_refresh(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.peek("a"), 1)
        c.put("c", 3)
        self.assertNotIn("a", c)
        self.assertEqual((c.hits, c.misses), (0, 0))

    def test_miss_does_not_change_order(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        self.assertIsNone(c.get("zz"))
        self.assertEqual(c.keys(), ["a", "b"])
        self.assertEqual(c.misses, 1)

    def test_memoize_keeps_hot_key(self):
        calls = []

        @memoize(maxsize=2)
        def f(x):
            calls.append(x)
            return x * 10

        for x in [1, 2, 1, 3, 1, 3]:
            self.assertEqual(f(x), x * 10)
        self.assertEqual(calls, [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
