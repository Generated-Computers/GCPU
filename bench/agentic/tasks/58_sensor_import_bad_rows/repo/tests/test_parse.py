import datetime
import unittest

from sensorlog import ParseError, Reading, parse_row, parse_timestamp, parse_value, summarize

UTC = datetime.timezone.utc


class TestParse(unittest.TestCase):
    def test_timestamp_utc(self):
        self.assertEqual(parse_timestamp("2024-03-01T10:15:00"), datetime.datetime(2024, 3, 1, 10, 15, tzinfo=UTC))
        self.assertEqual(parse_timestamp("2024-03-01 10:15:00"), datetime.datetime(2024, 3, 1, 10, 15, tzinfo=UTC))

    def test_timestamp_offset(self):
        self.assertEqual(parse_timestamp("2024-03-01T11:15:00+01:00"),
                         datetime.datetime(2024, 3, 1, 10, 15, tzinfo=UTC))

    def test_value(self):
        self.assertEqual(parse_value("12.5"), 12.5)
        self.assertEqual(parse_value("-3"), -3.0)

    def test_row(self):
        r = parse_row(["2024-03-01T10:15:00", " s-01 ", "21.5"])
        self.assertEqual(r, Reading(datetime.datetime(2024, 3, 1, 10, 15, tzinfo=UTC), "s-01", 21.5))
        with self.assertRaises(ParseError) as cm:
            parse_row(["2024-03-01T10:15:00", "  ", "21.5"])
        self.assertEqual(str(cm.exception), "missing sensor")
        with self.assertRaises(ParseError) as cm:
            parse_row(["2024-03-01T10:15:00", "s-01"])
        self.assertEqual(str(cm.exception), "wrong number of columns")

    def test_summarize(self):
        t = datetime.datetime(2024, 3, 1, tzinfo=UTC)
        rs = [Reading(t, "a", 1.0), Reading(t + datetime.timedelta(hours=1), "a", 3.0)]
        s = summarize(rs)["a"]
        self.assertEqual((s["count"], s["min"], s["max"], s["mean"]), (2, 1.0, 3.0, 2.0))


if __name__ == "__main__":
    unittest.main()
