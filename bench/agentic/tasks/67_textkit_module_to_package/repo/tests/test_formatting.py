import unittest

from textkit.formatting import (DEFAULT_ALIGN, _pad, _visible_len, column_widths, format_duration, format_number,
                                format_percent, format_row, format_table, human_bytes, parse_duration)


class TextHelpers(unittest.TestCase):
    def test_visible_len_ignores_ansi(self):
        self.assertEqual(_visible_len("\x1b[1mbold\x1b[0m"), 4)

    def test_pad(self):
        self.assertEqual(_pad("ab", 5), "ab   ")
        self.assertEqual(_pad("ab", 5, "right"), "   ab")
        self.assertEqual(_pad("ab", 5, "center"), " ab  ")
        self.assertEqual(_pad("abcdef", 3), "abcdef")


class Numbers(unittest.TestCase):
    def test_format_number(self):
        self.assertEqual(format_number(1234567), "1,234,567")
        self.assertEqual(format_number(1234567.891), "1,234,567.89")
        self.assertEqual(format_number(2.5, decimals=3), "2.500")
        self.assertEqual(format_number(1234.5, sep=" "), "1 234.5")

    def test_human_bytes(self):
        self.assertEqual(human_bytes(999), "999 B")
        self.assertEqual(human_bytes(1536), "1.5 KB")
        self.assertEqual(human_bytes(1536, binary=True), "1.5 KiB")
        self.assertEqual(human_bytes(4700000000), "4.7 GB")

    def test_format_percent(self):
        self.assertEqual(format_percent(0.256), "25.6%")
        self.assertEqual(format_percent(0.256, decimals=0), "26%")


class Durations(unittest.TestCase):
    def test_format(self):
        self.assertEqual(format_duration(59), "59s")
        self.assertEqual(format_duration(3725), "1h 02m 05s")
        self.assertEqual(format_duration(-120), "-2m 00s")

    def test_parse(self):
        self.assertEqual(parse_duration("1h 30m"), 5400)
        self.assertEqual(parse_duration("2d4h"), 187200)
        self.assertEqual(parse_duration(" 45 "), 45)
        with self.assertRaises(ValueError):
            parse_duration("1x")


class Tables(unittest.TestCase):
    def test_default_align(self):
        self.assertEqual(DEFAULT_ALIGN, "left")

    def test_widths_and_rows(self):
        self.assertEqual(column_widths([["a", "bbb"], ["cc"]]), [2, 3])
        self.assertEqual(format_row(["a", "b"], [3, 3], "right"), "  a |   b")

    def test_table(self):
        table = format_table([("apples", 3), ("kiwis", 1200)], headers=["fruit", "count"])
        self.assertEqual(table.split("\n"), [
            "fruit  | count",
            "-------+------",
            "apples |     3",
            "kiwis  | 1,200",
        ])


if __name__ == "__main__":
    unittest.main()
