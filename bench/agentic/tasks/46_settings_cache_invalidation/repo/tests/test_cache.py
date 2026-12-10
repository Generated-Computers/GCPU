import unittest

from cfgstore import CachedStore, Store


def sample():
    return CachedStore(Store({"db": {"host": "localhost", "port": 5432}, "log": {"level": "info"}}))


class CacheTests(unittest.TestCase):
    def test_repeated_reads_hit(self):
        s = sample()
        self.assertEqual(s.get("db.port"), 5432)
        self.assertEqual(s.get("db.port"), 5432)
        self.assertEqual(s.section("log"), {"level": "info"})
        self.assertEqual(s.section("log"), {"level": "info"})
        self.assertEqual((s.hits, s.misses), (2, 2))

    def test_set_same_path(self):
        s = sample()
        s.get("db.port")
        s.set("db.port", 5433)
        self.assertEqual(s.get("db.port"), 5433)

    def test_missing_with_default(self):
        s = sample()
        self.assertEqual(s.get("db.user", "postgres"), "postgres")
        with self.assertRaises(KeyError):
            s.get("db.user")


if __name__ == "__main__":
    unittest.main()
