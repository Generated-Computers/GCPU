import unittest
from decimal import Decimal

from invoicer.money import fmt_money, fmt_qty, parse_decimal, round_cents


class ParseDecimalTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(parse_decimal("3"), Decimal("3"))
        self.assertEqual(parse_decimal("19.99"), Decimal("19.99"))
        self.assertEqual(parse_decimal(" 0.5 "), Decimal("0.5"))

    def test_rejects(self):
        for bad in ("abc", "-1", "nan", "inf", "", "1.2.3", "1,5", "12,50"):
            with self.assertRaises(ValueError, msg=bad):
                parse_decimal(bad)


class RoundingTest(unittest.TestCase):
    def test_half_up(self):
        self.assertEqual(round_cents(Decimal("0.125")), Decimal("0.13"))
        self.assertEqual(round_cents(Decimal("0.124")), Decimal("0.12"))
        self.assertEqual(round_cents(Decimal("2.675")), Decimal("2.68"))

    def test_format(self):
        self.assertEqual(fmt_money(Decimal("1299.5")), "1299.50")
        self.assertEqual(fmt_qty(Decimal("1.50")), "1.5")
        self.assertEqual(fmt_qty(Decimal("1000")), "1000")
        self.assertEqual(fmt_qty(Decimal("3")), "3")


if __name__ == "__main__":
    unittest.main()
