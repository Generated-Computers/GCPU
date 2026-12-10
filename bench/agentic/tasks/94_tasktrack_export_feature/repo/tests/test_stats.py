from helpers import StoreCase


class StatsTests(StoreCase):
    def test_counts(self):
        rc, out = self.run_cli("stats", "--today", "2024-02-15")
        self.assertEqual(rc, 0)
        self.assertEqual(out, "open: 3\ndone: 1\noverdue: 1\n")

    def test_nothing_overdue_before_due_dates(self):
        rc, out = self.run_cli("stats", "--today", "2024-01-01")
        self.assertIn("overdue: 0", out)
