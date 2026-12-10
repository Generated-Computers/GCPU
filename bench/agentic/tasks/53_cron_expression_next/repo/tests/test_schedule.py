import unittest
from datetime import datetime

from cronlite import CronError, next_runs, parse


class ScheduleTests(unittest.TestCase):
    def test_daily(self):
        self.assertEqual(next_runs("30 9 * * *", datetime(2025, 1, 6, 10, 0), 2),
                         [datetime(2025, 1, 7, 9, 30), datetime(2025, 1, 8, 9, 30)])

    def test_strictly_after(self):
        self.assertEqual(next_runs("30 9 * * *", datetime(2025, 1, 6, 9, 30)), [datetime(2025, 1, 7, 9, 30)])
        self.assertEqual(next_runs("30 9 * * *", datetime(2025, 1, 6, 9, 29, 59)), [datetime(2025, 1, 6, 9, 30)])

    def test_every_minute(self):
        self.assertEqual(next_runs("* * * * *", datetime(2025, 12, 31, 23, 59, 30), 2),
                         [datetime(2026, 1, 1, 0, 0), datetime(2026, 1, 1, 0, 1)])

    def test_weekday(self):
        # 2025-01-06 is a Monday; 0 = Sunday
        self.assertEqual(next_runs("0 8 * * 0", datetime(2025, 1, 6)), [datetime(2025, 1, 12, 8, 0)])

    def test_matches(self):
        s = parse("15 * * 2 *")
        self.assertTrue(s.matches(datetime(2024, 2, 29, 7, 15, 59)))
        self.assertFalse(s.matches(datetime(2024, 3, 1, 7, 15)))

    def test_never(self):
        with self.assertRaises(CronError):
            next_runs("0 0 31 4 *", datetime(2025, 1, 1))


if __name__ == "__main__":
    unittest.main()
