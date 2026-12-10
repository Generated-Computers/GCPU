"""Import products from a CSV file into the catalog database.

    python3 -m catalog.importer FILE.csv --db catalog.db

The CSV file has a header row naming the columns sku, name, price and stock (any order, other
columns ignored), then one product per row (prices in EUR, e.g. 4.35). The import is an
idempotent upsert keyed by SKU; see import_csv for the rules.
"""
import argparse
import csv
import re
import sys
from collections import namedtuple

from . import db

ImportResult = namedtuple("ImportResult", "inserted updated unchanged skipped")

COLUMNS = ("sku", "name", "price", "stock")
_PRICE = re.compile(r"([0-9]+)(?:\.([0-9]{1,2}))?")
_STOCK = re.compile(r"[0-9]+")


def parse_price(text):
    """'12' -> 1200, '12.5' -> 1250, '0.29' -> 29 (exact, no floats); ValueError otherwise."""
    m = _PRICE.fullmatch(text)
    if not m:
        raise ValueError("invalid price %r" % text)
    return int(m.group(1)) * 100 + int((m.group(2) or "").ljust(2, "0"))


def _parse_row(row):
    """(sku, name, price_cents, stock) for a DictReader row; ValueError with the reason if invalid."""
    values = {}
    for col in COLUMNS:
        value = row.get(col)
        value = "" if value is None else value.strip()
        if not value:
            raise ValueError("missing %s" % col)
        values[col] = value
    price = parse_price(values["price"])
    if not _STOCK.fullmatch(values["stock"]):
        raise ValueError("invalid stock %r" % values["stock"])
    return values["sku"].upper(), values["name"], price, int(values["stock"])


def import_csv(conn, path, err=None):
    """Import the products in the CSV file `path`; returns an ImportResult with the row counts.

    Rows are applied in file order against the current database state: new SKUs are inserted
    (version 1), rows identical to the stored product are left alone (unchanged), other rows
    update the product and bump its version. Invalid rows are skipped and reported on `err`
    (default: sys.stderr) as 'line N: <reason>'. Everything runs in one transaction.
    """
    err = err if err is not None else sys.stderr
    counts = {"inserted": 0, "updated": 0, "unchanged": 0, "skipped": 0}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        for col in COLUMNS:
            if col not in fields:
                raise ValueError("missing column: %s" % col)
        try:
            for row in reader:
                try:
                    sku, name, price, stock = _parse_row(row)
                except ValueError as e:
                    print("line %d: %s" % (reader.line_num, e), file=err)
                    counts["skipped"] += 1
                    continue
                current = conn.execute("SELECT name, price_cents, stock FROM products WHERE sku = ?",
                                       (sku,)).fetchone()
                if current is None:
                    conn.execute("INSERT INTO products (sku, name, price_cents, stock, version) "
                                 "VALUES (?, ?, ?, ?, 1)", (sku, name, price, stock))
                    counts["inserted"] += 1
                elif tuple(current) == (name, price, stock):
                    counts["unchanged"] += 1
                else:
                    conn.execute("UPDATE products SET name = ?, price_cents = ?, stock = ?, version = version + 1 "
                                 "WHERE sku = ?", (name, price, stock, sku))
                    counts["updated"] += 1
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return ImportResult(counts["inserted"], counts["updated"], counts["unchanged"], counts["skipped"])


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
