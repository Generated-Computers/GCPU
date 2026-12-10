import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from decimal import Decimal

from billing import Invoice, Line, load_invoice, money, mul, render, tax_amount, to_decimal, total
from billing.__main__ import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = Decimal


def cli(path):
    buf = io.StringIO()
    with redirect_stdout(buf):
        main(["invoice", path])
    return buf.getvalue().splitlines()


class HiddenInvoices(unittest.TestCase):
    def test_acme(self):
        self.assertEqual(cli(os.path.join(ROOT, "data", "acme.json")), [
            "Invoice ACME-2024-017 (ACME Corp)",
            "  3 x Turbine housing @ 411,522.63 = 1,234,567.89",
            "  12 x Install crew (days) @ 1,450.00 = 17,400.00",
            "  1 x Freight @ 3,875.50 = 3,875.50",
            "Subtotal: 1,255,843.39",
            "Discount 2%: -25,116.87",
            "Tax 19%: 233,838.04",
            "Total: 1,464,564.56",
        ])

    def test_inv3(self):
        self.assertEqual(cli(os.path.join(ROOT, "data", "inv3.json"))[-2:], ["Tax 5%: 0.13", "Total: 2.63"])

    def test_fleet_unchanged(self):
        self.assertEqual(cli(os.path.join(ROOT, "data", "fleet.json")), [
            "Invoice FL-0912 (Northside Couriers)",
            "  45 x Diesel (l) @ 1.789 = 80.51",
            "  312.5 x Charging (kWh) @ 0.2844 = 88.88",
            "  2 x Car wash @ 7.90 = 15.80",
            "Subtotal: 185.19",
            "Tax 19%: 35.19",
            "Total: 220.38",
        ])

    def test_json_numbers_exact(self):
        inv = {"number": "X-1", "customer": "C", "tax_percent": 0, "discount_percent": 0,
               "lines": [{"description": "a", "qty": 1, "unit_price": 1.005},
                         {"description": "b", "qty": 25, "unit_price": 1.601},
                         {"description": "c", "qty": 187.5, "unit_price": 0.2828}]}
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            with open(p, "w") as f:
                json.dump(inv, f)
            got = load_invoice(p)
        self.assertEqual([l.total for l in got.lines], [D("1.01"), D("40.03"), D("53.03")])
        self.assertEqual(got.total, D("94.07"))


class HiddenAmounts(unittest.TestCase):
    def test_float_inputs_taken_as_written(self):
        self.assertEqual(to_decimal(1.005), D("1.005"))
        self.assertEqual(to_decimal(0.1), D("0.1"))
        self.assertEqual(money(2.675), D("2.68"))
        self.assertEqual(money(1.005), D("1.01"))
        self.assertEqual(Line("Diesel", 45, 1.789).total, D("80.51"))
        self.assertEqual(Line("x", 1, 1.015).total, D("1.02"))
        self.assertEqual(Line("x", 5, 1.003).total, D("5.02"))

    def test_large_amounts_exact(self):
        self.assertEqual(mul(3, D("411522.63")), D("1234567.89"))
        self.assertEqual(Line("x", 7, "142857142857.14").total, D("999999999999.98"))
        self.assertEqual(total([D("999999999999.98"), D("0.01")]), D("999999999999.99"))
        self.assertEqual(total([D("123456789.01")] * 3), D("370370367.03"))
        inv = Invoice("B-1", "Big", [Line("Plant", 1, "800000000000.00"), Line("Fee", 3, "33333.33")],
                      tax_percent=19, discount_percent="1.5")
        self.assertEqual(inv.subtotal, D("800000099999.99"))
        self.assertEqual(inv.discount, D("12000001500.00"))
        self.assertEqual(inv.tax, D("149720018715.00"))
        self.assertEqual(inv.total, D("937720117214.99"))
        self.assertEqual(render(inv).splitlines()[-1], "Total: 937,720,117,214.99")

    def test_tax_half_up(self):
        self.assertEqual(tax_amount(D("2.50"), 5), D("0.13"))
        self.assertEqual(tax_amount(D("0.50"), 5), D("0.03"))
        self.assertEqual(tax_amount(D("-2.50"), 5), D("-0.13"))
        self.assertEqual(tax_amount(D("10.50"), 1), D("0.11"))
        self.assertEqual(tax_amount(D("1000000.50"), 1), D("10000.01"))

    def test_credit_note(self):
        inv = Invoice("CN-1", "C", [Line("Refund", -1, "2.50")], tax_percent=5)
        self.assertEqual((inv.subtotal, inv.tax, inv.total), (D("-2.50"), D("-0.13"), D("-2.63")))


if __name__ == "__main__":
    unittest.main()
