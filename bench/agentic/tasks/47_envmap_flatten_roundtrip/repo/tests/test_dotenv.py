import unittest

from envmap import dumps, loads


class DotenvTests(unittest.TestCase):
    def test_dumps_sorted(self):
        self.assertEqual(dumps({"B": "2", "A": "x=y"}), "A=x=y\nB=2\n")

    def test_loads(self):
        self.assertEqual(loads("# c\n\nA=x=y\nB=\n"), {"A": "x=y", "B": ""})

    def test_newline_rejected(self):
        with self.assertRaises(ValueError):
            dumps({"A": "a\nb"})


if __name__ == "__main__":
    unittest.main()
