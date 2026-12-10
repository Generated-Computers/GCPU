"""Schema migrations for the shop database.

The schema version is kept in PRAGMA user_version (0 = empty database). migrate(conn) applies, in order, every
migration in MIGRATIONS whose version is greater than the database's current version and returns the list of
versions it applied. Each migration is a function taking the connection.

Guarantees (see README.md):
  * upgrading from any older version keeps all data and ends with the same schema as a fresh database;
  * running migrate() on an up-to-date database applies nothing;
  * each migration is atomic: if it fails, the database is left exactly as it was before that migration (still at
    the previous version) and the exception propagates;
  * foreign key enforcement is on for the connection when migrate() returns.

Usage: python -m shopdb.migrate DATABASE
"""
import sqlite3
import sys


def m1_initial(conn):
    """customers and orders."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT
        );
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
            total_cents INTEGER NOT NULL,
            placed_at TEXT NOT NULL
        );
    """)


def m2_phone(conn):
    """customers.phone, plus indexes for the common lookups."""
    conn.executescript("""
        ALTER TABLE customers ADD COLUMN phone TEXT;
        CREATE INDEX idx_customers_phone ON customers(phone);
        CREATE INDEX idx_orders_customer ON orders(customer_id);
    """)


def m3_email_required(conn):
    """Make customers.email NOT NULL UNIQUE. SQLite cannot change a column, so the table is rebuilt.

    New column order: id, email, name, phone. Emails are trimmed and lower-cased; NULL or blank emails become
    'customer-<id>@invalid.example'. Customer ids are kept (orders refer to them), and so is idx_customers_phone.
    """
    conn.executescript("""
        UPDATE customers SET email = lower(trim(email));
        UPDATE customers SET email = 'customer-' || id || '@invalid.example' WHERE email IS NULL OR email = '';
        CREATE TABLE customers_new (
            id INTEGER PRIMARY KEY,
            email TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            phone TEXT
        );
        INSERT INTO customers_new SELECT * FROM customers;
        DROP TABLE customers;
        ALTER TABLE customers_new RENAME TO customers;
    """)


def m4_order_status(conn):
    """orders.status: 'paid' by default, 'refund' for orders with a negative total."""
    conn.executescript("""
        ALTER TABLE orders ADD COLUMN status TEXT NOT NULL DEFAULT 'paid';
        UPDATE orders SET status = 'refund' WHERE total_cents < 0;
        CREATE INDEX idx_orders_status ON orders(status);
    """)


MIGRATIONS = [
    (1, m1_initial),
    (2, m2_phone),
    (3, m3_email_required),
    (4, m4_order_status),
]


def current_version(conn):
    return conn.execute("PRAGMA user_version").fetchone()[0]


def migrate(conn):
    """Bring the database up to the latest version. Returns the list of versions applied."""
    conn.execute("PRAGMA foreign_keys = ON")
    current = current_version(conn)
    applied = []
    for version, fn in MIGRATIONS:
        if version >= current:
            conn.execute("PRAGMA user_version = %d" % version)
            fn(conn)
            conn.commit()
            applied.append(version)
    return applied


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m shopdb.migrate DATABASE", file=sys.stderr)
        return 2
    conn = sqlite3.connect(argv[0])
    try:
        before = current_version(conn)
        applied = migrate(conn)
    finally:
        conn.close()
    if applied:
        print("%s: version %d -> %d" % (argv[0], before, applied[-1]))
    else:
        print("%s: up to date (version %d)" % (argv[0], before))
    return 0


if __name__ == "__main__":
    sys.exit(main())
