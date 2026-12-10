import unittest

from cachekit import LRUCache, memoize


class TestLRUCache(unittest.TestCase):
    def test_put_get(self):
        c = LRUCache(3)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.get("zz", "dflt"), "dflt")
        self.assertEqual((c.hits, c.misses), (1, 1))
        self.assertEqual(len(c), 2)
        self.assertIn("b", c)

    def test_evicts_oldest_insert(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("c", 3)
        self.assertNotIn("a", c)
        self.assertEqual(c.keys(), ["b", "c"])
        self.assertEqual(c.evictions, 1)

    def test_none_value(self):
        c = LRUCache(2)
        c.put("a", None)
        self.assertIsNone(c.get("a", "dflt"))
        self.assertEqual(c.hits, 1)

    def test_pop_clear(self):
        c = LRUCache(2)
        c.put("a", 1)
        self.assertEqual(c.pop("a"), 1)
        self.assertEqual(c.pop("a", 0), 0)
        c.put("b", 2)
        c.clear()
        self.assertEqual(len(c), 0)

    def test_bad_capacity(self):
        with self.assertRaises(ValueError):
            LRUCache(0)


class TestMemoize(unittest.TestCase):
    def test_caches(self):
        calls = []

        @memoize(maxsize=4)
        def square(x):
            calls.append(x)
            return x * x

        self.assertEqual(square(3), 9)
        self.assertEqual(square(3), 9)
        self.assertEqual(square(x=3), 9)
        self.assertEqual(calls, [3, 3])
        square.cache_clear()
        square(3)
        self.assertEqual(calls, [3, 3, 3])


if __name__ == "__main__":
    unittest.main()
