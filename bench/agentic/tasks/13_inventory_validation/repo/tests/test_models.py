import unittest

from stockroom import Inventory, Item


class TestItem(unittest.TestCase):
    def test_value(self):
        self.assertAlmostEqual(Item("BOL-0042", "bolt", 10, 0.5).value, 5.0)

    def test_defaults(self):
        it = Item("NUT-0007", "nut")
        self.assertEqual((it.qty, it.unit_price), (0, 0.0))


class TestInventory(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory([Item("BOL-0042", "bolt", 10, 0.5), Item("WSH-0010", "washer", 3, 0.25)])

    def test_duplicate(self):
        with self.assertRaises(KeyError):
            self.inv.add(Item("BOL-0042", "other bolt"))

    def test_restock_remove(self):
        self.assertEqual(self.inv.restock("WSH-0010", 7), 10)
        self.assertEqual(self.inv.remove("BOL-0042", 4), 6)

    def test_unknown(self):
        with self.assertRaises(KeyError):
            self.inv.remove("ZZZ-0000", 1)

    def test_totals(self):
        self.assertEqual(self.inv.total_value(), 5.75)
        self.assertEqual([i.sku for i in self.inv.low_stock(5)], ["WSH-0010"])


if __name__ == "__main__":
    unittest.main()
