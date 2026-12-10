import unittest
from decimal import Decimal

from ledger import Invoice, Money


def amounts(parts):
    return [p.amount for p in parts]


class HiddenRound(unittest.TestCase):
    def check(self, amount, cur, want):
        got = Money(amount, cur).round()
        self.assertEqual(got.currency, cur)
        self.assertEqual(str(got.amount), want, (amount, cur))

    def test_half_up_usd(self):
        for amount, want in [("2.675", "2.68"), ("2.665", "2.67"), ("1.005", "1.01"), ("0.125", "0.13"),
                             ("0.135", "0.14"), ("1.004999", "1.00"), ("-2.675", "-2.68"),
                             ("123456789.125", "123456789.13")]:
            self.check(amount, "USD", want)

    def test_minor_units_per_currency(self):
        self.check("2.5", "JPY", "3")
        self.check("3.5", "JPY", "4")
        self.check("1234.49", "JPY", "1234")
        self.check("1.2345", "KWD", "1.235")
        self.check("0.0005", "BHD", "0.001")

    def test_exact_places(self):
        self.check("10", "USD", "10.00")
        self.check("10.5", "EUR", "10.50")
        self.check("7", "KWD", "7.000")
        self.check("7.000", "JPY", "7")
        self.check(Decimal("0.1"), "USD", "0.10")

    def test_split_usd(self):
        self.assertEqual(amounts(Money("100", "USD").split(3)),
                         [Decimal("33.34"), Decimal("33.33"), Decimal("33.33")])
        self.assertEqual(amounts(Money("0.05", "USD").split(3)), [Decimal("0.02"), Decimal("0.02"), Decimal("0.01")])
        self.assertEqual(amounts(Money("0.01", "USD").split(3)), [Decimal("0.01"), Decimal("0"), Decimal("0")])

    def test_split_other_currencies(self):
        self.assertEqual(amounts(Money("1000", "JPY").split(3)), [Decimal(334), Decimal(333), Decimal(333)])
        self.assertEqual(amounts(Money("1", "KWD").split(3)),
                         [Decimal("0.334"), Decimal("0.333"), Decimal("0.333")])
        self.assertEqual(amounts(Money("5", "JPY").split(4)), [Decimal(2), Decimal(1), Decimal(1), Decimal(1)])

    def test_allocate_ratios(self):
        self.assertEqual(amounts(Money("0.05", "USD").allocate([3, 7])), [Decimal("0.02"), Decimal("0.03")])
        self.assertEqual(amounts(Money("100", "USD").allocate([1, 1, 1, 1, 1, 1, 1])),
                         [Decimal("14.29")] * 4 + [Decimal("14.28")] * 3)
        self.assertEqual(amounts(Money("10", "USD").allocate([0, 1])), [Decimal("0"), Decimal("10")])
        self.assertEqual(amounts(Money("99", "JPY").allocate([70, 20, 10])), [Decimal(70), Decimal(20), Decimal(9)])

    def test_parts_sum_and_units(self):
        for cur in ("USD", "JPY", "KWD"):
            unit = {"USD": Decimal("0.01"), "JPY": Decimal(1), "KWD": Decimal("0.001")}[cur]
            for amount in ("0", "1", "10.007", "99.99", "1234.5"):
                total = Money(amount, cur).round().amount
                for n in range(1, 8):
                    parts = amounts(Money(amount, cur).split(n))
                    self.assertEqual(len(parts), n)
                    self.assertEqual(sum(parts), total, (cur, amount, n))
                    for p in parts:
                        self.assertEqual(p % unit, 0, (cur, amount, n, parts))
                    self.assertLessEqual(max(parts) - min(parts), unit)
                    self.assertEqual(parts, sorted(parts, reverse=True))


class HiddenInvoice(unittest.TestCase):
    def test_float_tax_rate(self):
        inv = Invoice("USD", tax_rate=0.0725)
        inv.add_line("service", 1, "10.00")
        self.assertEqual(inv.tax().amount, Decimal("0.73"))
        self.assertEqual(inv.total().amount, Decimal("10.73"))

    def test_line_rounding(self):
        inv = Invoice("USD", tax_rate="0.1")
        inv.add_line("bolt", 3, "0.335")
        inv.add_line("nut", "1.5", "0.03")
        self.assertEqual(inv.lines[0].total().amount, Decimal("1.01"))
        self.assertEqual(inv.lines[1].total().amount, Decimal("0.05"))
        self.assertEqual(inv.subtotal().amount, Decimal("1.06"))
        self.assertEqual(inv.tax().amount, Decimal("0.11"))
        self.assertEqual(inv.total().amount, Decimal("1.17"))

    def test_jpy_invoice_split(self):
        inv = Invoice("JPY", tax_rate=0.1)
        inv.add_line("tea", 1, "1005")
        self.assertEqual(inv.tax().amount, Decimal(101))
        self.assertEqual(inv.total().amount, Decimal(1106))
        self.assertEqual(amounts(inv.split(4)), [Decimal(277), Decimal(277), Decimal(276), Decimal(276)])


if __name__ == "__main__":
    unittest.main()
