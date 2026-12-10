import unittest

from cfgstore import Store


def sample():
    return Store({"db": {"host": "localhost", "port": 5432}, "log": {"level": "info"}})


class StoreTests(unittest.TestCase):
    def test_get(self):
        s = sample()
        self.assertEqual(s.get("db.port"), 5432)
        self.assertEqual(s.get("db.user", "postgres"), "postgres")
        with self.assertRaises(KeyError):
            s.get("db.user")
        with self.assertRaises(KeyError):
            s.get("db.port.x")

    def test_section(self):
        s = sample()
        self.assertEqual(s.section("log"), {"level": "info"})
        self.assertEqual(sorted(s.section("")), ["db", "log"])
        with self.assertRaises(TypeError):
            s.section("db.port")
        with self.assertRaises(KeyError):
            s.section("cache")

    def test_set_creates_sections(self):
        s = sample()
        s.set("db.pool.size", 10)
        self.assertEqual(s.section("db.pool"), {"size": 10})
        with self.assertRaises(TypeError):
            s.set("db.port.x", 1)
        with self.assertRaises(ValueError):
            s.set("", 1)

    def test_delete(self):
        s = sample()
        s.delete("db.host")
        self.assertEqual(s.section("db"), {"port": 5432})
        with self.assertRaises(KeyError):
            s.delete("db.host")

    def test_returned_values_are_copies(self):
        s = sample()
        s.section("db")["port"] = 1
        self.assertEqual(s.get("db.port"), 5432)


if __name__ == "__main__":
    unittest.main()
