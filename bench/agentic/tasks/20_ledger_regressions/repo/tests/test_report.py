import unittest

from ledger import Entry, balances, load, monthly_totals, render_report, top_expenses

SAMPLE = load("data/sample.ledger")


class TestReport(unittest.TestCase):
    def test_balances(self):
        self.assertEqual(balances(SAMPLE), {"fees": -5, "food": -21670, "fun": -4599, "refund": 5, "rent": -285000,
                                            "salary": 900000, "travel": -24000})

    def test_monthly_q1(self):
        self.assertEqual(monthly_totals(SAMPLE), {"2024-01": 183330, "2024-02": 188401, "2024-03": 193000})

    def test_monthly_single(self):
        self.assertEqual(monthly_totals(SAMPLE[:2]), {"2024-01": 205000})

    def test_top_expenses(self):
        top = top_expenses(SAMPLE, 5)
        self.assertEqual([(e.date, e.amount) for e in top],
                         [("2024-01-03", -95000), ("2024-02-02", -95000), ("2024-03-02", -95000),
                          ("2024-01-20", -12000), ("2024-02-14", -12000)])
        self.assertEqual(top_expenses([Entry("2024-01-01", "a", 100)]), [])

    def test_render(self):
        entries = [Entry("2024-04-01", "salary", 250000), Entry("2024-04-02", "food", -1234),
                   Entry("2024-05-01", "fees", -5)]
        self.assertEqual(render_report(entries),
                         "Balances\n"
                         "  fees                -0.05\n"
                         "  food               -12.34\n"
                         "  salary           2,500.00\n"
                         "Monthly\n"
                         "  2024-04          2,487.66\n"
                         "  2024-05             -0.05\n")


if __name__ == "__main__":
    unittest.main()
