import unittest

from cfgstore.paths import is_ancestor, join_path, parent_paths, split_path


class PathTests(unittest.TestCase):
    def test_split_join(self):
        self.assertEqual(split_path("db.pool.size"), ["db", "pool", "size"])
        self.assertEqual(split_path(""), [])
        self.assertEqual(join_path(["db", "port"]), "db.port")
        for bad in ["db..port", ".db", "db."]:
            with self.assertRaises(ValueError):
                split_path(bad)

    def test_ancestors(self):
        self.assertTrue(is_ancestor("", "db"))
        self.assertTrue(is_ancestor("db", "db.port"))
        self.assertFalse(is_ancestor("db", "dbx.host"))
        self.assertFalse(is_ancestor("db", "db"))
        self.assertEqual(parent_paths("db.pool.size"), ["db.pool", "db", ""])


if __name__ == "__main__":
    unittest.main()
