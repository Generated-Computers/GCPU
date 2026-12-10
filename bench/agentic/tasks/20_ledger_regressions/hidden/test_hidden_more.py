import unittest
from decimal import Decimal

from ledger import Entry, apply_rate, format_cents, monthly_totals, parse_amount, render_report, split, top_expenses


class HiddenMoney(unittest.TestCase):
    def test_parse_more(self):
        cases = {"-1,000.01": -100001, "-7": -700, "-0.5": -50, "+0.99": 99, " -3.4 ": -340, "-0": 0,
                 "-0.01": -1, "-12,345.67": -1234567}
        for text, cents in cases.items():
            self.assertEqual(parse_amount(text), cents, text)

    def test_format_more(self):
        cases = {-1: "-0.01", -99: "-0.99", -100000: "-1,000.00", 1: "0.01", 99: "0.99", -1234567: "-12,345.67",
                 100: "1.00", -101: "-1.01"}
        for cents, text in cases.items():
            self.assertEqual(format_cents(cents), text, cents)
        for c in range(-1050, 1051, 7):
            self.assertEqual(parse_amount(format_cents(c)), c)

    def test_split_more(self):
        self.assertEqual(split(-7, 2), [-4, -3])
        self.assertEqual(split(-1, 3), [-1, 0, 0])
        self.assertEqual(split(10, 4), [3, 3, 2, 2])
        self.assertEqual(split(-10, 4), [-3, -3, -2, -2])
        self.assertEqual(split(0, 3), [0, 0, 0])
        for c in range(-25, 26):
            for p in range(1, 7):
                s = split(c, p)
                self.assertEqual((len(s), sum(s)), (p, c), (c, p))
                self.assertLessEqual(max(s) - min(s), 1, (c, p))
                self.assertEqual([abs(x) for x in s], sorted((abs(x) for x in s), reverse=True), (c, p))

    def test_apply_rate_more(self):
        self.assertEqual(apply_rate(45, "0.5"), 23)
        self.assertEqual(apply_rate(-45, "0.5"), -23)
        self.assertEqual(apply_rate(250, "0.01"), 3)
        self.assertEqual(apply_rate(50, "0.29"), 15)
        self.assertEqual(apply_rate(-50, "0.29"), -15)
        self.assertEqual(apply_rate(10, 0.15), 2)
        self.assertEqual(apply_rate(-10, 0.15), -2)
        self.assertEqual(apply_rate(1, "0.004"), 0)
        self.assertEqual(apply_rate(333, "1.5"), 500)
        self.assertEqual(apply_rate(100, Decimal("0.125")), 13)
        self.assertEqual(apply_rate(7, 2), 14)
        self.assertIsInstance(apply_rate(7, "0.5"), int)


class HiddenReport(unittest.TestCase):
    ENTRIES = [Entry("2024-05-03", "food", -500, "b"), Entry("2024-04-30", "pay", 10000),
               Entry("2024-05-01", "food", -500, "a"), Entry("2024-05-03", "food", -500, "c"),
               Entry("2024-04-02", "rent", -7000), Entry("2024-05-09", "misc", -1)]

    def test_monthly_repeatable(self):
        first = monthly_totals(self.ENTRIES)
        self.assertEqual(first, {"2024-04": 3000, "2024-05": -1501})
        self.assertEqual(list(first), ["2024-04", "2024-05"])
        self.assertEqual(monthly_totals(self.ENTRIES), first)
        self.assertEqual(monthly_totals(self.ENTRIES[:1]), {"2024-05": -500})
        self.assertEqual(monthly_totals([]), {})

    def test_top_ties(self):
        top = top_expenses(self.ENTRIES, 4)
        self.assertEqual([(e.date, e.amount, e.memo) for e in top],
                         [("2024-04-02", -7000, ""), ("2024-05-01", -500, "a"), ("2024-05-03", -500, "b"),
                          ("2024-05-03", -500, "c")])
        self.assertEqual(len(top_expenses(self.ENTRIES, 50)), 5)
        self.assertEqual(top_expenses(self.ENTRIES, 1)[0].account, "rent")

    def test_render_more(self):
        self.assertEqual(render_report(self.ENTRIES),
                         "Balances\n"
                         "  food               -15.00\n"
                         "  misc                -0.01\n"
                         "  pay                100.00\n"
                         "  rent               -70.00\n"
                         "Monthly\n"
                         "  2024-04             30.00\n"
                         "  2024-05            -15.01\n")
        self.assertEqual(render_report(self.ENTRIES), render_report(self.ENTRIES))


if __name__ == "__main__":
    unittest.main()
