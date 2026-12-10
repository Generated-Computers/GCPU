import unittest
from datetime import timedelta

from jobctl.durations import format_duration, parse_duration


class ParseDuration(unittest.TestCase):
    def test_values(self):
        self.assertEqual(parse_duration("45s"), timedelta(seconds=45))
        self.assertEqual(parse_duration("5m"), timedelta(minutes=5))
        self.assertEqual(parse_duration("1h30m"), timedelta(hours=1, minutes=30))
        self.assertEqual(parse_duration("2d 4h"), timedelta(days=2, hours=4))
        self.assertEqual(parse_duration(" 90 "), timedelta(seconds=90))
        self.assertEqual(parse_duration("1H"), timedelta(hours=1))

    def test_invalid(self):
        for bad in ["", "  ", "5x", "h", "1h1h", "m5", "1.5h", "-5s", "1h junk"]:
            with self.assertRaises(ValueError, msg=bad):
                parse_duration(bad)


class FormatDuration(unittest.TestCase):
    def test_values(self):
        self.assertEqual(format_duration(timedelta(0)), "0s")
        self.assertEqual(format_duration(timedelta(seconds=45)), "45s")
        self.assertEqual(format_duration(timedelta(seconds=5400)), "1h30m")
        self.assertEqual(format_duration(timedelta(seconds=90061.9)), "1d1h1m1s")

    def test_errors(self):
        with self.assertRaises(ValueError):
            format_duration(timedelta(seconds=-1))
        with self.assertRaises(TypeError):
            format_duration(5400)

    def test_roundtrip(self):
        for s in ["1d", "3h5s", "59m59s", "2d23h"]:
            self.assertEqual(format_duration(parse_duration(s)), s)


if __name__ == "__main__":
    unittest.main()
