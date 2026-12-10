import ast
import os
import unittest

import invent
import invent.core as core
import invent.models as models
import invent.queries as queries

MODEL_NAMES = ["InventoryError", "OutOfStock", "Item", "Inventory"]
QUERY_NAMES = ["filter_by_tag", "low_stock", "total_value", "search", "group_by_category"]


class Hidden(unittest.TestCase):
    def test_definitions_live_in_new_modules(self):
        for name in MODEL_NAMES:
            self.assertEqual(getattr(models, name).__module__, "invent.models", name)
        for name in QUERY_NAMES:
            self.assertEqual(getattr(queries, name).__module__, "invent.queries", name)

    def test_shim_and_package_reexport_same_objects(self):
        for name in MODEL_NAMES:
            self.assertIs(getattr(core, name), getattr(models, name), name)
            self.assertIs(getattr(invent, name), getattr(models, name), name)
        for name in QUERY_NAMES:
            self.assertIs(getattr(core, name), getattr(queries, name), name)
            self.assertIs(getattr(invent, name), getattr(queries, name), name)
        self.assertEqual(set(invent.__all__), set(MODEL_NAMES + QUERY_NAMES))

    def test_shim_defines_nothing(self):
        with open(core.__file__) as f:
            tree = ast.parse(f.read())
        defs = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        self.assertEqual(defs, [], "invent/core.py must only re-export")

    def test_behaviour(self):
        inv = models.Inventory([
            models.Item("a-1", "Steel  Bolt", 15, qty=40, tags=["Metal"], category="Hardware"),
            models.Item("a-2", "Brass Bolt", 25, qty=2, tags=["metal", "Sale"], category="hardware"),
            models.Item("t-9", "Torque Wrench", 4999, qty=0, tags=["tool"], category="tools"),
        ])
        self.assertEqual(inv.report(), "3 items, value $6.50, low stock: T-9, A-2")
        self.assertEqual(inv.report(threshold=1), "3 items, value $6.50, low stock: T-9")
        self.assertEqual([i.sku for i in queries.search(inv, "BOLT")], ["A-1", "A-2"])
        self.assertEqual([i.sku for i in queries.filter_by_tag(inv, " METAL ")], ["A-1", "A-2"])
        self.assertEqual(list(queries.group_by_category(inv)), ["hardware", "tools"])
        with self.assertRaises(core.OutOfStock):
            inv.take("t-9", 1)
        with self.assertRaises(core.InventoryError):
            inv.get("nope")
        try:
            inv.take("a-2", 3)
        except invent.InventoryError as e:
            self.assertIsInstance(e, models.OutOfStock)
            self.assertEqual((e.sku, e.wanted, e.available), ("A-2", 3, 2))
        else:
            self.fail("OutOfStock not raised")


if __name__ == "__main__":
    unittest.main()
