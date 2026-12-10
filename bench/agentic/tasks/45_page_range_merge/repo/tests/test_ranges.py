import unittest

from pagesel import canonical, format_ranges, parse_ranges


class ParseTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_ranges("1-3, 5 ,8-9"), [(1, 3), (5, 5), (8, 9)])

    def test_bad(self):
        for bad in ["", "3-1", "0", "a", "1,,2", "2-x"]:
            with self.assertRaises(ValueError):
                parse_ranges(bad)

    def test_format(self):
        self.assertEqual(format_ranges([(1, 3), (5, 5)]), "1-3,5")

    def test_canonical_simple(self):
        self.assertEqual(canonical("1-3,8-9"), "1-3,8-9")
        self.assertEqual(canonical("1-5,3-7"), "1-7")


if __name__ == "__main__":
    unittest.main()
