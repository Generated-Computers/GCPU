"""Catalog database.

    products(sku TEXT PRIMARY KEY,            -- always upper case, e.g. 'TEA-001'
             name TEXT NOT NULL,
             price_cents INTEGER NOT NULL,    -- 4.35 EUR is stored as 435
             stock INTEGER NOT NULL,
             version INTEGER NOT NULL)        -- 1 when inserted, +1 every time the row changes
"""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    price_cents INTEGER NOT NULL,
    stock INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 1
);
"""


def connect(path):
    """Open (and if needed create) a catalog database."""
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def _as_dict(row):
    return {"sku": row[0], "name": row[1], "price_cents": row[2], "stock": row[3], "version": row[4]}


def get_product(conn, sku):
    """The product with this SKU as a dict, or None."""
    row = conn.execute("SELECT sku, name, price_cents, stock, version FROM products WHERE sku = ?",
                       (sku.upper(),)).fetchone()
    return None if row is None else _as_dict(row)


def all_products(conn):
    """Every product as a dict, ordered by SKU."""
    rows = conn.execute("SELECT sku, name, price_cents, stock, version FROM products ORDER BY sku")
    return [_as_dict(r) for r in rows]
