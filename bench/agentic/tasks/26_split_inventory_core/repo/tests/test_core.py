import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from invent import cli
from invent.core import (Inventory, InventoryError, Item, OutOfStock, filter_by_tag, group_by_category,
                         low_stock, search, total_value)


def sample():
    return Inventory([
        Item("w-1", "Blue  Widget", 250, qty=3, tags=["Blue", "sale"], category="Widgets"),
        Item("w-2", "Red Widget", 300, qty=10, tags=["red"], category="widgets"),
        Item("g-1", "Gizmo", 1999, qty=1, tags=["SALE"], category="gadgets"),
    ])


class TestCore(unittest.TestCase):
    def test_item(self):
        item = Item("w-1", "Blue Widget", 250, qty=3, tags=[" Blue "])
        self.assertEqual((item.sku, item.value, item.tags, item.category), ("W-1", 750, frozenset(["blue"]), "misc"))
        with self.assertRaises(InventoryError):
            Item("x", "bad", -1)

    def test_inventory(self):
        inv = sample()
        self.assertEqual(len(inv), 3)
        self.assertIn("g-1", inv)
        with self.assertRaises(InventoryError):
            inv.add(Item("W-1", "dup", 1))
        with self.assertRaises(OutOfStock) as cm:
            inv.take("w-1", 5)
        self.assertEqual((cm.exception.wanted, cm.exception.available), (5, 3))
        inv.take("w-1", 2)
        inv.restock("g-1", 4)
        self.assertEqual((inv.get("W-1").qty, inv.get("G-1").qty), (1, 5))
        inv.remove("w-2")
        self.assertNotIn("W-2", inv)

    def test_queries(self):
        inv = sample()
        self.assertEqual([i.sku for i in filter_by_tag(inv, "SALE")], ["W-1", "G-1"])
        self.assertEqual([i.sku for i in low_stock(inv)], ["G-1", "W-1"])
        self.assertEqual(total_value(inv), 750 + 3000 + 1999)
        self.assertEqual([i.sku for i in search(inv, "blue widget")], ["W-1"])
        self.assertEqual([i.sku for i in search(inv, "G-1")], ["G-1"])
        self.assertEqual({k: [i.sku for i in v] for k, v in group_by_category(inv).items()},
                         {"gadgets": ["G-1"], "widgets": ["W-1", "W-2"]})

    def test_report(self):
        self.assertEqual(sample().report(), "3 items, value $57.49, low stock: G-1, W-1")
        self.assertEqual(Inventory().report(), "0 items, value $0.00, low stock: none")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "stock.json")
            with open(path, "w") as f:
                json.dump([i.to_dict() for i in sample()], f)
            out = io.StringIO()
            with redirect_stdout(out):
                cli.main([path, "--threshold", "2"])
                cli.main([path, "--search", "widget"])
            self.assertEqual(out.getvalue(), "3 items, value $57.49, low stock: G-1\nreorder G-1 (1 left)\n"
                                             "W-1  Blue  Widget\nW-2  Red Widget\n")


if __name__ == "__main__":
    unittest.main()
