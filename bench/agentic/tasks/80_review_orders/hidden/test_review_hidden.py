import gc
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from decimal import Decimal

from orderdesk import LineItem, Order, OrderService, OrderStore
from orderdesk.errors import OrderNotFound
from orderdesk.invoices import render_invoice, write_invoice
from orderdesk.money import format_money
from orderdesk.pricing import apply_discount

D = Decimal


def big_order():
    return Order(7, "Zoë Müller", [
        LineItem("BOLT-M8", "Hex bolt M8", "0.10", 1200),
        LineItem("DRILL-X", "Cordless drill", "999.99", 1),
        LineItem("WASHER", "Washer", "0.125", 3),
        LineItem("GLUE-1", "Wood glue", "2.50", 1),
    ], tax_pct=19)


INVOICE_7 = """INVOICE 7
Customer: Zoë Müller

  1200 x BOLT-M8 Hex bolt M8 @ 0.10 EUR = 120.00 EUR
  1 x DRILL-X Cordless drill @ 999.99 EUR = 999.99 EUR
  3 x WASHER Washer @ 0.13 EUR = 0.38 EUR
  1 x GLUE-1 Wood glue @ 2.50 EUR = 2.50 EUR

Subtotal: 1,122.87 EUR
VAT 19%: 213.35 EUR
Total: 1,336.22 EUR
"""


class DbTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db = os.path.join(self.tmp, "orders.db")
        self.store = OrderStore(self.db)
        self.svc = OrderService(self.store)
        self.svc.place(big_order())
        self.svc.place(Order(8, "O'Brien", [LineItem("A", "a", "5.00", 1)]))
        self.svc.place(Order(9, "ACME", [LineItem("P", "p", 0.1, 3), LineItem("Q", "q", "1.005", 1),
                                         LineItem("R", "r", 19, 2), LineItem("S", "s", D("2.675"), 1)], tax_pct=7))
        self.store.close()
        self.store = OrderStore(self.db)
        self.svc = OrderService(self.store)

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.tmp)

    def cli(self, *args):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        p = subprocess.run([sys.executable, "-m", "orderdesk", "--db", self.db] + list(args), cwd=os.getcwd(),
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=30)
        return p.returncode, p.stdout.decode("utf-8"), p.stderr.decode("utf-8")


class Comment1Decimal(DbTest):
    def test_line_items(self):
        cases = [(0.1, 3, "0.1", "0.30"), ("1.005", 1, "1.005", "1.01"), (1.005, 1, "1.005", "1.01"),
                 (19, 2, "19", "38.00"), (D("2.675"), 1, "2.675", "2.68"), ("0.10", 3, "0.10", "0.30")]
        for price, qty, want_price, want_total in cases:
            item = LineItem("X", "x", price, qty)
            self.assertIsInstance(item.unit_price, Decimal, repr(price))
            self.assertEqual(item.unit_price, D(want_price), repr(price))
            self.assertIsInstance(item.total(), Decimal)
            self.assertEqual(str(item.total()), want_total, repr(price))

    def test_order_totals(self):
        o = Order(1, "c", [LineItem("A", "a", "2.50", 1)], tax_pct=19)
        self.assertEqual([str(o.subtotal()), str(o.tax()), str(o.total())], ["2.50", "0.48", "2.98"])
        o = big_order()
        self.assertEqual([str(o.subtotal()), str(o.tax()), str(o.total())], ["1122.87", "213.35", "1336.22"])
        for v in (o.subtotal(), o.tax(), o.total()):
            self.assertIsInstance(v, Decimal)

    def test_storage_roundtrip(self):
        o = self.svc.get_order(9)
        self.assertEqual([i.unit_price for i in o.items], [D("0.1"), D("1.005"), D("19"), D("2.675")])
        for i in o.items:
            self.assertIsInstance(i.unit_price, Decimal)
        self.assertEqual([str(i.total()) for i in o.items], ["0.30", "1.01", "38.00", "2.68"])
        self.assertEqual(str(o.total()), "44.93")
        self.assertEqual(str(self.svc.get_order(7).total()), "1336.22")


class Comment2Discount(DbTest):
    def test_new_order_and_argument_untouched(self):
        o = big_order()
        before = [(i.sku, i.unit_price, i.qty) for i in o.items]
        items_before = list(o.items)
        d = apply_discount(o, 50)
        self.assertIsNot(d, o)
        self.assertEqual([(i.sku, i.unit_price, i.qty) for i in o.items], before)
        self.assertEqual(o.items, items_before)
        for a, b in zip(o.items, d.items):
            self.assertIsNot(a, b)
        self.assertEqual((d.order_id, d.customer, d.tax_pct), (7, o.customer, 19))
        self.assertEqual([i.unit_price for i in d.items], [D("0.05"), D("500.00"), D("0.06"), D("1.25")])
        o2 = Order(2, "c", [LineItem("A", "a", "10.05", 1)])
        self.assertEqual(apply_discount(o2, 50).items[0].unit_price, D("5.03"))
        self.assertEqual(o2.items[0].unit_price, D("10.05"))

    def test_quote(self):
        self.assertEqual(self.svc.quote(7, 10), (D("1336.22"), D("1202.58")))
        self.assertEqual(self.svc.get_order(7).total(), D("1336.22"))


class Comment3Sql(DbTest):
    def test_parameters(self):
        self.assertEqual([o.order_id for o in self.svc.orders_for("O'Brien")], [8])
        self.assertEqual(self.svc.orders_for("x' OR '1'='1"), [])
        self.assertEqual(self.store.find_orders_by_customer("' OR 1=1 --"), [])
        self.assertEqual([o.order_id for o in self.store.find_orders_by_customer("Zoë Müller")], [7])
        self.assertEqual(self.svc.orders_for("nobody"), [])


class Comment4NotFound(DbTest):
    def test_exception(self):
        self.assertTrue(issubclass(OrderNotFound, LookupError))
        with self.assertRaises(OrderNotFound) as cm:
            self.svc.get_order(999)
        self.assertEqual(cm.exception.order_id, 999)
        self.assertEqual(str(cm.exception), "order 999 not found")
        with self.assertRaises(OrderNotFound):
            self.svc.quote(998, 5)

    def test_cli(self):
        out_file = os.path.join(self.tmp, "inv.txt")
        for args in (["show", "999"], ["invoice", "999", out_file], ["quote", "999", "10"]):
            code, out, err = self.cli(*args)
            self.assertEqual((code, out, err.strip()), (1, "", "order 999 not found"), args)
        self.assertFalse(os.path.exists(out_file))


class Comment5FileHandle(DbTest):
    def test_no_leak(self):
        path = os.path.join(self.tmp, "inv-7.txt")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            write_invoice(big_order(), path)
            gc.collect()
        self.assertEqual([x for x in w if issubclass(x.category, ResourceWarning)], [])
        with open(path, "rb") as f:
            self.assertEqual(f.read().decode("utf-8"), INVOICE_7)


class Comment6Money(DbTest):
    def test_format_money(self):
        cases = {"1234.5": "1,234.50 EUR", "0.125": "0.13 EUR", "-1234.567": "-1,234.57 EUR", "0": "0.00 EUR",
                 "1000000": "1,000,000.00 EUR", "999.995": "1,000.00 EUR", "2.675": "2.68 EUR", "12.3": "12.30 EUR"}
        for amount, want in cases.items():
            self.assertEqual(format_money(D(amount)), want, amount)

    def test_invoice_text(self):
        self.assertEqual(render_invoice(big_order()), INVOICE_7)

    def test_cli_output(self):
        self.assertEqual(self.cli("show", "7"), (0, "order 7 for Zoë Müller\n"
                                                    "  BOLT-M8 x1200 @ 0.10 EUR\n"
                                                    "  DRILL-X x1 @ 999.99 EUR\n"
                                                    "  WASHER x3 @ 0.13 EUR\n"
                                                    "  GLUE-1 x1 @ 2.50 EUR\n"
                                                    "Total: 1,336.22 EUR\n", ""))
        self.assertEqual(self.cli("customer", "Zoë Müller"), (0, "7 1,336.22 EUR\n", ""))
        self.assertEqual(self.cli("customer", "O'Brien"), (0, "8 5.00 EUR\n", ""))
        self.assertEqual(self.cli("quote", "7", "10"), (0, "regular 1,336.22 EUR, with 10% off 1,202.58 EUR\n", ""))
        out_file = os.path.join(self.tmp, "inv.txt")
        self.assertEqual(self.cli("invoice", "7", out_file), (0, "wrote %s\n" % out_file, ""))
        with open(out_file, encoding="utf-8") as f:
            self.assertEqual(f.read(), INVOICE_7)


if __name__ == "__main__":
    unittest.main()
