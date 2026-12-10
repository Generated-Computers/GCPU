"""Database helpers for salesrep.

Schema (SQLite):

    customers(id INTEGER PRIMARY KEY, name TEXT NOT NULL, region TEXT NOT NULL)
    orders(id INTEGER PRIMARY KEY,
           customer_id INTEGER NOT NULL REFERENCES customers(id),
           placed_at TEXT NOT NULL,        -- UTC timestamp, always 'YYYY-MM-DDTHH:MM:SS'
           amount_cents INTEGER NOT NULL,
           status TEXT NOT NULL)           -- 'paid', 'shipped' or 'cancelled'
"""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    placed_at TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    status TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
"""


def connect(path=":memory:"):
    """Open (and if needed create) a salesrep database."""
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def load_sql(conn, path):
    """Run the SQL statements in `path` (used for fixtures and imports)."""
    with open(path, encoding="utf-8") as f:
        conn.executescript(f.read())
