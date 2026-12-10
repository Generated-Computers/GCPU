import os
import tempfile
import unittest

from stockroom import load_inventory
from stockroom.loader import save_inventory


class TestLoader(unittest.TestCase):
    def test_sample(self):
        inv = load_inventory("data/stock.json")
        self.assertEqual(len(inv), 4)
        self.assertEqual([i.sku for i in inv.low_stock(10)], ["SCR-1001", "WSH-0010"])

    def test_roundtrip(self):
        inv = load_inventory("data/stock.json")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "out.json")
            save_inventory(inv, p)
            again = load_inventory(p)
        self.assertEqual([i.to_dict() for i in again], [i.to_dict() for i in inv])


if __name__ == "__main__":
    unittest.main()
