import unittest
from datetime import date, datetime

from notesapp.util.text import format_date, parse_tags, slugify, truncate


class TestHelpers(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(slugify("Hello, World!"), "hello-world")
        self.assertEqual(slugify("!!!"), "note")

    def test_truncate(self):
        self.assertEqual(truncate("short"), "short")
        self.assertEqual(truncate("a  b   c"), "a b c")
        self.assertEqual(truncate("abcdefghij", width=8), "abcde...")

    def test_parse_tags(self):
        self.assertEqual(parse_tags("a, B ,a,,c"), ["a", "b", "c"])
        self.assertEqual(parse_tags(["X", "x", " y "]), ["x", "y"])

    def test_format_date(self):
        self.assertEqual(format_date(date(2026, 3, 1)), "2026-03-01")
        self.assertEqual(format_date(datetime(2026, 3, 1, 12, 30)), "2026-03-01")
        self.assertEqual(format_date("2026-03-01T08:00:00"), "2026-03-01")
        with self.assertRaises(TypeError):
            format_date(20260301)


if __name__ == "__main__":
    unittest.main()
