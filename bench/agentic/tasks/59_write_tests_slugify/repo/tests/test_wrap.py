import unittest

from textkit import shorten, wrap


class TestWrap(unittest.TestCase):
    def test_wrap(self):
        self.assertEqual(wrap("the quick brown fox jumps", 10), ["the quick", "brown fox", "jumps"])
        self.assertEqual(wrap("   ", 10), [])
        self.assertEqual(wrap("supercalifragilistic is long", 8), ["supercalifragilistic", "is long"])
        with self.assertRaises(ValueError):
            wrap("x", 0)

    def test_shorten(self):
        self.assertEqual(shorten("Hello   world", 20), "Hello world")
        self.assertEqual(shorten("Hello there world", 15), "Hello there...")


if __name__ == "__main__":
    unittest.main()
