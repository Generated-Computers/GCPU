import json
import os
import tempfile
import unittest

from stockroom import Inventory, Item, load_inventory


class HiddenItem(unittest.TestCase):
    def check(self, exc, msg, *args, **kw):
        with self.assertRaises(exc) as cm:
            Item(*args, **kw)
        self.assertEqual(str(cm.exception), msg)

    def test_valid(self):
        it = Item("ABC-0001", "thing", 0, 0)
        self.assertEqual((it.sku, it.name, it.qty, it.unit_price), ("ABC-0001", "thing", 0, 0))
        Item("XYZ-9999", " x ", qty=3, unit_price=2.5)

    def test_sku(self):
        for bad in ["abc-0001", "AB-0001", "ABCD-0001", "ABC-001", "ABC-00011", "ABC_0001", "ABC-000a", " ABC-0001",
                    "", "ÄBC-0001"]:
            self.check(ValueError, "invalid sku: %r" % bad, bad, "n", 1, 1.0)
        self.check(ValueError, "invalid sku: 1234", 1234, "n", 1, 1.0)
        self.check(ValueError, "invalid sku: None", None, "n", 1, 1.0)

    def test_name(self):
        for bad in ["", "   ", "\t\n", None, 5]:
            self.check(ValueError, "name must not be empty", "ABC-0001", bad, 1, 1.0)

    def test_qty(self):
        for bad in [1.0, "3", None, True, False]:
            self.check(TypeError, "qty must be an int", "ABC-0001", "n", bad, 1.0)
        self.check(ValueError, "qty must be >= 0", "ABC-0001", "n", -1, 1.0)
        self.check(ValueError, "qty must be >= 0", "ABC-0001", "n", qty=-100)

    def test_price(self):
        for bad in ["1.5", None, True, [1]]:
            self.check(TypeError, "unit_price must be a number", "ABC-0001", "n", 1, bad)
        self.check(ValueError, "unit_price must be >= 0", "ABC-0001", "n", 1, -0.01)
        self.check(ValueError, "unit_price must be >= 0", "ABC-0001", "n", unit_price=-3)


class HiddenInventory(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory([Item("BOL-0042", "bolt", 3, 0.5)])

    def test_not_enough(self):
        with self.assertRaises(ValueError) as cm:
            self.inv.remove("BOL-0042", 5)
        self.assertEqual(str(cm.exception), "not enough stock for BOL-0042: have 3, need 5")
        self.assertEqual(self.inv.get("BOL-0042").qty, 3)

    def test_remove_all_ok(self):
        self.assertEqual(self.inv.remove("BOL-0042", 3), 0)
        with self.assertRaises(ValueError) as cm:
            self.inv.remove("BOL-0042", 1)
        self.assertEqual(str(cm.exception), "not enough stock for BOL-0042: have 0, need 1")

    def test_bad_n(self):
        for meth in (self.inv.remove, self.inv.restock):
            for bad in [0, -2, 1.0, "2", True, None]:
                with self.assertRaises(ValueError) as cm:
                    meth("BOL-0042", bad)
                self.assertEqual(str(cm.exception), "n must be a positive int")
        self.assertEqual(self.inv.get("BOL-0042").qty, 3)
        self.assertEqual(self.inv.restock("BOL-0042", 2), 5)

    def test_unknown_still_keyerror(self):
        with self.assertRaises(KeyError):
            self.inv.remove("ZZZ-0000", 1)
        with self.assertRaises(KeyError):
            self.inv.restock("ZZZ-0000", 1)

    def test_loader_rejects(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "bad.json")
            with open(p, "w") as f:
                json.dump([{"sku": "BOL-0042", "name": "bolt", "qty": 1, "unit_price": 0.1},
                           {"sku": "WSH-0010", "name": "washer", "qty": -4, "unit_price": 0.1}], f)
            with self.assertRaises(ValueError) as cm:
                load_inventory(p)
            self.assertIn("qty must be >= 0", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
