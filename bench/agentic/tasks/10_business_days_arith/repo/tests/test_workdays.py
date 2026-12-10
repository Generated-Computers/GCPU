import datetime
import os
import unittest

from workdays import BusinessCalendar, parse_holidays

D = datetime.date
EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


class TestCalendar(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(EXAMPLES, "us-2024.txt")) as fh:
            self.cal = BusinessCalendar(parse_holidays(fh.read()))

    def test_is_business_day(self):
        self.assertTrue(self.cal.is_business_day(D(2024, 3, 1)))
        self.assertFalse(self.cal.is_business_day(D(2024, 3, 2)))
        self.assertFalse(self.cal.is_business_day(D(2024, 7, 4)))

    def test_next_previous(self):
        self.assertEqual(self.cal.next_business_day(D(2024, 3, 1)), D(2024, 3, 4))
        self.assertEqual(self.cal.previous_business_day(D(2024, 3, 4)), D(2024, 3, 1))
        self.assertEqual(self.cal.next_business_day(D(2024, 7, 3)), D(2024, 7, 5))

    def test_add_forward(self):
        self.assertEqual(self.cal.add_business_days(D(2024, 3, 6), 5), D(2024, 3, 13))
        self.assertEqual(self.cal.add_business_days(D(2024, 7, 3), 1), D(2024, 7, 5))
        self.assertEqual(self.cal.add_business_days(D(2024, 3, 1), 1), D(2024, 3, 4))

    def test_custom_weekend(self):
        cal = BusinessCalendar(weekend=(4, 5))  # Friday/Saturday
        self.assertTrue(cal.is_business_day(D(2024, 3, 3)))
        self.assertEqual(cal.next_business_day(D(2024, 2, 29)), D(2024, 3, 3))
        with self.assertRaises(ValueError):
            BusinessCalendar(weekend=range(7))


class TestHolidays(unittest.TestCase):
    def test_parse(self):
        got = parse_holidays("# x\n2024-01-01 New Year\n\n2024-12-25\n")
        self.assertEqual(got, {D(2024, 1, 1): "New Year", D(2024, 12, 25): "holiday"})
        with self.assertRaises(ValueError):
            parse_holidays("2024-13-01 bad")


if __name__ == "__main__":
    unittest.main()
