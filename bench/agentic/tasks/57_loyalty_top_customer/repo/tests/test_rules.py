import datetime
import unittest

from loyalty import Purchase, points_for, tier, totals
from loyalty.io import parse_cents

D = datetime.date


class TestRules(unittest.TestCase):
    def test_parse_cents(self):
        self.assertEqual([parse_cents(x) for x in ["23.90", "-15", "0.5", "7.05"]], [2390, -1500, 50, 705])

    def test_points(self):
        self.assertEqual(points_for(Purchase(D(2024, 7, 3), "C001", "groceries", 2390)), 23)   # Wednesday
        self.assertEqual(points_for(Purchase(D(2024, 7, 3), "C001", "books", 2390)), 46)
        self.assertEqual(points_for(Purchase(D(2024, 7, 6), "C001", "books", 2390)), 69)       # Saturday
        self.assertEqual(points_for(Purchase(D(2024, 7, 7), "C001", "garden", 999)), 40)      # Sunday: 27 + 13
        self.assertEqual(points_for(Purchase(D(2024, 7, 3), "C001", "books", -2390)), -46)

    def test_tier(self):
        self.assertEqual([tier(p) for p in (0, 499, 500, 1999, 2000)], ["basic", "basic", "silver", "silver", "gold"])

    def test_totals_range(self):
        ps = [Purchase(D(2024, 7, 31), "A", "groceries", 1000), Purchase(D(2024, 8, 1), "A", "groceries", 500),
              Purchase(D(2024, 8, 1), "B", "groceries", 100)]
        self.assertEqual(totals(ps), {"A": 15, "B": 1})
        self.assertEqual(totals(ps, until=D(2024, 7, 31)), {"A": 10})
        self.assertEqual(totals(ps, since=D(2024, 8, 1)), {"A": 5, "B": 1})


if __name__ == "__main__":
    unittest.main()
