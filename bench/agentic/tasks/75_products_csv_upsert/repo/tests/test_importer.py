import io
import os
import unittest

from catalog import db
from catalog.importer import ImportResult, import_csv

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "samples")


class ImporterTest(unittest.TestCase):
    def setUp(self):
        self.conn = db.connect(":memory:")
        self.err = io.StringIO()

    def tearDown(self):
        self.conn.close()

    def run_import(self, name):
        return import_csv(self.conn, os.path.join(SAMPLES, name), err=self.err)

    def test_fresh_import(self):
        self.assertEqual(self.run_import("products.csv"), ImportResult(4, 0, 0, 0))
        self.assertEqual(db.all_products(self.conn), [
            {"sku": "MUG-010", "name": "Stoneware Mug", "price_cents": 1200, "stock": 15, "version": 1},
            {"sku": "TEA-001", "name": "Sencha Green Tea", "price_cents": 435, "stock": 120, "version": 1},
            {"sku": "TEA-002", "name": "Earl Grey", "price_cents": 310, "stock": 80, "version": 1},
            {"sku": "TEA-003", "name": "Rooibos", "price_cents": 250, "stock": 0, "version": 1},
        ])

    def test_reimport_is_noop(self):
        self.run_import("products.csv")
        self.assertEqual(self.run_import("products.csv"), ImportResult(0, 0, 4, 0))
        self.assertEqual({p["version"] for p in db.all_products(self.conn)}, {1})

    def test_update(self):
        self.run_import("products.csv")
        self.assertEqual(self.run_import("update.csv"), ImportResult(1, 1, 1, 0))
        self.assertEqual(db.get_product(self.conn, "tea-002"),
                         {"sku": "TEA-002", "name": "Earl Grey", "price_cents": 310, "stock": 75, "version": 2})
        self.assertEqual(db.get_product(self.conn, "TEA-003")["version"], 1)
        self.assertEqual(db.get_product(self.conn, "TEA-004")["price_cents"], 995)


if __name__ == "__main__":
    unittest.main()
