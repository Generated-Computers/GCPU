import unittest
from decimal import Decimal

from ledger import CurrencyMismatch, Money, UnknownCurrency


class TestMoney(unittest.TestCase):
    def test_construct(self):
        self.assertEqual(Money("1.10", "usd").amount, Decimal("1.10"))
        self.assertEqual(Money(0.1, "USD").amount, Decimal("0.1"))
        with self.assertRaises(UnknownCurrency):
            Money(1, "XXX")

    def test_arithmetic(self):
        a = Money("1.25", "USD")
        self.assertEqual(a + Money("0.75", "USD"), Money("2.00", "USD"))
        self.assertEqual(a * 3, Money("3.75", "USD"))
        self.assertEqual(-a, Money("-1.25", "USD"))
        with self.assertRaises(CurrencyMismatch):
            a + Money(1, "EUR")

    def test_round_simple(self):
        self.assertEqual(Money("1.234", "USD").round(), Money("1.23", "USD"))
        self.assertEqual(Money("1.236", "USD").round(), Money("1.24", "USD"))

    def test_split_even(self):
        self.assertEqual(Money("9", "USD").split(3), [Money(3, "USD")] * 3)

    def test_allocate_bad_ratios(self):
        with self.assertRaises(ValueError):
            Money(1, "USD").allocate([0, 0])


if __name__ == "__main__":
    unittest.main()
