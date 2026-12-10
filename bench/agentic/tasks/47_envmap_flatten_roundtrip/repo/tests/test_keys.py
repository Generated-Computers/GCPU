import unittest

from envmap.keys import check_key, make_name, split_name


class KeyTests(unittest.TestCase):
    def test_valid(self):
        for k in ["db", "DB", "max_conn", "a1_b2", "Http2"]:
            self.assertEqual(check_key(k), k)

    def test_invalid(self):
        for k in ["", "1db", "_db", "db_", "a__b", "a-b", "a.b", 3]:
            with self.assertRaises(ValueError):
                check_key(k)

    def test_names(self):
        self.assertEqual(make_name(["APP", "db", "host"]), "APP__db__host")
        self.assertEqual(split_name("APP__db__host"), ["APP", "db", "host"])


if __name__ == "__main__":
    unittest.main()
