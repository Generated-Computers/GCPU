import unittest

from jobctl.durations import format_duration, parse_duration


class ParseDuration(unittest.TestCase):
    def test_values(self):
        self.assertEqual(parse_duration("45s"), 45)
        self.assertEqual(parse_duration("5m"), 300)
        self.assertEqual(parse_duration("1h30m"), 5400)
        self.assertEqual(parse_duration("2d 4h"), 187200)
        self.assertEqual(parse_duration(" 90 "), 90)
        self.assertEqual(parse_duration("1H"), 3600)

    def test_invalid(self):
        for bad in ["", "  ", "5x", "h", "1h1h", "m5", "1.5h", "-5s", "1h junk"]:
            with self.assertRaises(ValueError, msg=bad):
                parse_duration(bad)


class FormatDuration(unittest.TestCase):
    def test_values(self):
        self.assertEqual(format_duration(0), "0s")
        self.assertEqual(format_duration(45), "45s")
        self.assertEqual(format_duration(5400), "1h30m")
        self.assertEqual(format_duration(90061), "1d1h1m1s")

    def test_negative(self):
        with self.assertRaises(ValueError):
            format_duration(-1)

    def test_roundtrip(self):
        for s in ["1d", "3h5s", "59m59s", "2d23h"]:
            self.assertEqual(format_duration(parse_duration(s)), s)


if __name__ == "__main__":
    unittest.main()
