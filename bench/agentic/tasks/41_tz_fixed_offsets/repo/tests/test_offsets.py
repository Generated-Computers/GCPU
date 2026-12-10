import unittest
from datetime import timedelta, timezone

from meetings import format_offset, parse_offset


class OffsetTests(unittest.TestCase):
    def test_parse_positive(self):
        self.assertEqual(parse_offset("+05:30"), timezone(timedelta(hours=5, minutes=30)))
        self.assertEqual(parse_offset("+0545"), timezone(timedelta(hours=5, minutes=45)))
        self.assertEqual(parse_offset("+01"), timezone(timedelta(hours=1)))
        self.assertEqual(parse_offset("Z"), timezone.utc)

    def test_parse_negative_whole_hours(self):
        self.assertEqual(parse_offset("-05:00"), timezone(timedelta(hours=-5)))

    def test_bad(self):
        for bad in ["", "5", "+5:30", "+24:00", "+05:60", "05:30", "+05:30:00"]:
            with self.assertRaises(ValueError):
                parse_offset(bad)

    def test_format(self):
        self.assertEqual(format_offset(timedelta(hours=5, minutes=30)), "+05:30")
        self.assertEqual(format_offset(timezone.utc), "+00:00")
        self.assertEqual(format_offset(parse_offset("-08")), "-08:00")


if __name__ == "__main__":
    unittest.main()
