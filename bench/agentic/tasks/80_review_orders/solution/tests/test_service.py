import os
import shutil
import tempfile
import unittest
from decimal import Decimal

from orderdesk import LineItem, Order, OrderService, OrderStore
from orderdesk.errors import OrderNotFound


class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = OrderStore(os.path.join(self.tmp, "o.db"))
        self.svc = OrderService(self.store)
        self.svc.place(Order(1, "ACME GmbH", [LineItem("A", "a", "4.00", 3)], tax_pct=10))
        self.svc.place(Order(2, "ACME GmbH", [LineItem("B", "b", "1.50", 2)]))
        self.svc.place(Order(3, "Other", [LineItem("C", "c", "9.99", 1)]))

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.tmp)

    def test_roundtrip(self):
        o = self.svc.get_order(1)
        self.assertEqual((o.customer, o.tax_pct, o.items), ("ACME GmbH", 10, [LineItem("A", "a", "4.00", 3)]))
        self.assertEqual(o.total(), Decimal("13.20"))

    def test_missing_order(self):
        with self.assertRaises(OrderNotFound):
            self.svc.get_order(99)

    def test_orders_for(self):
        self.assertEqual([o.order_id for o in self.svc.orders_for("ACME GmbH")], [1, 2])

    def test_quote(self):
        self.assertEqual(self.svc.quote(3, 0), (Decimal("9.99"), Decimal("9.99")))


if __name__ == "__main__":
    unittest.main()
