import unittest

from cachekit import LRUCache


class TestLRU(unittest.TestCase):
    def test_get_put(self):
        c = LRUCache(2)
        c.put("a", 1)
        self.assertEqual(c.get("a"), 1)
        self.assertIsNone(c.get("x"))
        self.assertEqual(c.get("x", 0), 0)
        s = c.stats()
        self.assertEqual((s["hits"], s["misses"], s["evictions"], s["size"]), (1, 2, 0, 1))

    def test_eviction_order(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")
        c.put("c", 3)
        self.assertEqual(c.keys(), ["a", "c"])
        self.assertNotIn("b", c)
        self.assertEqual(c.stats()["evictions"], 1)

    def test_put_existing_refreshes(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)
        c.put("c", 3)
        self.assertEqual(c.keys(), ["a", "c"])
        self.assertEqual(c.get("a"), 10)

    def test_contains_no_side_effects(self):
        c = LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        self.assertIn("a", c)
        c.put("c", 3)
        self.assertEqual(c.keys(), ["b", "c"])
        self.assertEqual(c.stats()["hits"], 0)

    def test_clear_and_capacity(self):
        c = LRUCache(3)
        c.put(1, 1)
        c.get(1)
        c.clear()
        self.assertEqual(len(c), 0)
        self.assertEqual(c.stats()["hits"], 1)
        with self.assertRaises(ValueError):
            LRUCache(0)


if __name__ == "__main__":
    unittest.main()
