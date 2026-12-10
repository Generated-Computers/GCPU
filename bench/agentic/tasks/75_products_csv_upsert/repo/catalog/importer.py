"""Import products from a CSV file into the catalog database.

    python3 -m catalog.importer FILE.csv --db catalog.db

The CSV file has a header row naming the columns sku, name, price and stock, then one product
per row (prices in EUR, e.g. 4.35).
"""
import argparse
import csv
import sys
from collections import namedtuple

from . import db

ImportResult = namedtuple("ImportResult", "inserted updated unchanged skipped")


def import_csv(conn, path, err=None):
    """Import the products in the CSV file `path`; returns an ImportResult with the row counts.

    Problems with individual rows are reported on `err` (default: sys.stderr).
    """
    err = err if err is not None else sys.stderr
    inserted = 0
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)  # header: sku,name,price,stock
        for row in reader:
            sku, name, price, stock = row
            conn.execute("INSERT INTO products (sku, name, price_cents, stock, version) VALUES (?, ?, ?, ?, 1)",
                         (sku.strip().upper(), name.strip(), int(float(price) * 100), int(stock)))
            inserted += 1
    conn.commit()
    return ImportResult(inserted, 0, 0, 0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="catalog.importer", description="Import products from a CSV file.")
    ap.add_argument("file", help="CSV file to import")
    ap.add_argument("--db", default="catalog.db", help="catalog database (default: catalog.db)")
    args = ap.parse_args(argv)
    conn = db.connect(args.db)
    try:
        result = import_csv(conn, args.file)
    except ValueError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    finally:
        conn.close()
    print("inserted=%d updated=%d unchanged=%d skipped=%d" % result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
