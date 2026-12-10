import io
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from catalog import db
from catalog.importer import ImportResult, import_csv

PRICES = """sku,name,price,stock
P-01,a,0.29,1
P-02,b,0.57,1
P-03,c,1.15,1
P-04,d,4.35,1
P-05,e,8.2,1
P-06,f,19.99,1
P-07,g,1.10,1
P-08,h,0.07,1
P-09,i,1005.10,1
P-10,j,0,1
P-11,k,7,1
P-12,l,2.675,1
"""
PRICE_CENTS = [29, 57, 115, 435, 820, 1999, 110, 7, 100510, 0, 700]

INVALID = """sku,name,price,stock
OK-1,Good,1.00,1
,No Sku,1.00,1
NO-NAME,  ,1.00,1
P-3DEC,Three decimals,1.005,1
P-NEG,Negative,-1.00,1
P-COMMA,Comma,"1,50",1
P-ABC,Letters,abc,1
S-NEG,Neg stock,1.00,-3
S-FRAC,Frac stock,1.00,2.5
S-EMPTY,Empty stock,1.00,
SHORT,Short row
OK-2, Fine ,  2.5 ,  7
P-DOTS,Two dots,1.2.3,1
"""
INVALID_LINES = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14}

SHUFFLED = "﻿price,notes,sku,stock,name\r\n4.35,ignore me,tea-001,120,Sencha\r\n\r\n2.5,,TEA-003,0, Rooibos \r\n"

REPEATED = """sku,name,price,stock
new-1,Widget,1.00,5
NEW-1,Widget,2.00,5
 new-1 ,Widget,2,5
NEW-2,Gadget,3.00,1

NEW-2,Gadget,3.00,1
"""

BASE = """sku,name,price,stock
A-1,Alpha,1.00,10
A-2,Beta,2.00,20
A-3,Gamma,3.00,30
A-4,Delta,4.00,40
"""
CHANGES = """sku,name,price,stock
A-1,Alpha,1.00,10
A-2,Beta Two,2.00,20
A-3,Gamma,3.01,30
A-4,Delta,4.00,39
A-5,Epsilon,5.00,50
"""


class HiddenUpsertTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.conn = db.connect(":memory:")

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def write(self, name, text):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        return path

    def run_import(self, text, name="in.csv"):
        err = io.StringIO()
        result = import_csv(self.conn, self.write(name, text), err=err)
        return tuple(result), err.getvalue()

    def test_exact_prices(self):
        result, err = self.run_import(PRICES)
        self.assertEqual(result, (11, 0, 0, 1))
        got = [p["price_cents"] for p in db.all_products(self.conn)]
        self.assertEqual(got, PRICE_CENTS)
        self.assertRegex(err, r"(?m)^line 13: \S")

    def test_invalid_rows_skipped_with_line_numbers(self):
        result, err = self.run_import(INVALID)
        self.assertEqual(result, (2, 0, 0, len(INVALID_LINES)))
        lines = {int(n) for n in re.findall(r"(?m)^line (\d+): \S", err)}
        self.assertEqual(lines, INVALID_LINES, err)
        self.assertEqual(db.all_products(self.conn), [
            {"sku": "OK-1", "name": "Good", "price_cents": 100, "stock": 1, "version": 1},
            {"sku": "OK-2", "name": "Fine", "price_cents": 250, "stock": 7, "version": 1},
        ])

    def test_bom_shuffled_columns_blank_lines(self):
        result, err = self.run_import(SHUFFLED)
        self.assertEqual(result, (2, 0, 0, 0), err)
        self.assertEqual(db.all_products(self.conn), [
            {"sku": "TEA-001", "name": "Sencha", "price_cents": 435, "stock": 120, "version": 1},
            {"sku": "TEA-003", "name": "Rooibos", "price_cents": 250, "stock": 0, "version": 1},
        ])

    def test_missing_column(self):
        self.run_import(BASE)
        before = db.all_products(self.conn)
        path = self.write("bad.csv", "sku,name,stock,notes\nA-1,Changed,5,x\nZ-9,New,1,y\n")
        with self.assertRaises(ValueError) as cm:
            import_csv(self.conn, path, err=io.StringIO())
        self.assertIn("price", str(cm.exception))
        self.conn.rollback()
        self.assertEqual(db.all_products(self.conn), before)

    def test_repeated_sku_in_one_file(self):
        result, err = self.run_import(REPEATED)
        self.assertEqual(result, (2, 1, 2, 0), err)
        self.assertEqual(db.get_product(self.conn, "NEW-1"),
                         {"sku": "NEW-1", "name": "Widget", "price_cents": 200, "stock": 5, "version": 2})
        self.assertEqual(db.get_product(self.conn, "NEW-2")["version"], 1)

    def test_versions_and_noop_rerun(self):
        self.assertEqual(self.run_import(BASE)[0], (4, 0, 0, 0))
        self.assertEqual(self.run_import(BASE)[0], (0, 0, 4, 0))
        self.assertEqual(self.run_import(CHANGES)[0], (1, 3, 1, 0))
        versions = {p["sku"]: p["version"] for p in db.all_products(self.conn)}
        self.assertEqual(versions, {"A-1": 1, "A-2": 2, "A-3": 2, "A-4": 2, "A-5": 1})
        self.assertEqual(db.get_product(self.conn, "A-3")["price_cents"], 301)
        self.assertEqual(db.get_product(self.conn, "A-2")["name"], "Beta Two")
        self.assertEqual(self.run_import(CHANGES)[0], (0, 0, 5, 0))
        self.assertEqual({p["sku"]: p["version"] for p in db.all_products(self.conn)}, versions)

    def test_single_transaction(self):
        self.conn.execute("CREATE TRIGGER boom BEFORE INSERT ON products WHEN NEW.sku = 'BOOM' "
                          "BEGIN SELECT RAISE(ABORT, 'boom'); END")
        self.conn.commit()
        path = self.write("t.csv", "sku,name,price,stock\nT-1,One,1.00,1\nT-2,Two,2.00,2\nBOOM,x,1.00,1\n")
        raised = False
        try:
            import_csv(self.conn, path, err=io.StringIO())
        except sqlite3.Error:
            raised = True
        self.conn.rollback()
        if raised:
            self.assertEqual(db.all_products(self.conn), [],
                             "rows before the failing one were committed: the import is not one transaction")

    def test_cli(self):
        dbpath = os.path.join(self.tmp.name, "cat.db")
        path = self.write("inv.csv", INVALID)
        p = subprocess.run([sys.executable, "-m", "catalog.importer", path, "--db", dbpath],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, "inserted=2 updated=0 unchanged=0 skipped=%d\n" % len(INVALID_LINES))
        self.assertIn("line 3: ", p.stderr)
        p = subprocess.run([sys.executable, "-m", "catalog.importer", path, "--db", dbpath],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.stdout, "inserted=0 updated=0 unchanged=2 skipped=%d\n" % len(INVALID_LINES))
        bad = self.write("bad.csv", "sku,price,stock\nX-1,1.00,1\n")
        p = subprocess.run([sys.executable, "-m", "catalog.importer", bad, "--db", dbpath],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual(p.returncode, 2)
        self.assertTrue(p.stderr.startswith("error: ") and "name" in p.stderr, p.stderr)
        conn = sqlite3.connect(dbpath)
        self.assertEqual(conn.execute("SELECT count(*) FROM products").fetchone()[0], 2)
        conn.close()


if __name__ == "__main__":
    unittest.main()
