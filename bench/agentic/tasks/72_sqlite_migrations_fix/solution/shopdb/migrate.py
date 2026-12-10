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


def _run(conn, statements):
    # conn.execute() rather than executescript(): executescript() COMMITs first, which would break atomicity.
    for sql in statements:
        conn.execute(sql)


def m1_initial(conn):
    """customers and orders."""
    _run(conn, [
        """CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
            total_cents INTEGER NOT NULL,
            placed_at TEXT NOT NULL
        )""",
    ])


def m2_phone(conn):
    """customers.phone, plus indexes for the common lookups."""
    _run(conn, [
        "ALTER TABLE customers ADD COLUMN phone TEXT",
        "CREATE INDEX idx_customers_phone ON customers(phone)",
        "CREATE INDEX idx_orders_customer ON orders(customer_id)",
    ])


def m3_email_required(conn):
    """Make customers.email NOT NULL UNIQUE. SQLite cannot change a column, so the table is rebuilt.

    New column order: id, email, name, phone. Emails are trimmed and lower-cased; NULL or blank emails become
    'customer-<id>@invalid.example'. Customer ids are kept (orders refer to them), and so is idx_customers_phone.
    Must run with foreign keys off (see _apply), otherwise dropping the old table cascades to orders.
    """
    _run(conn, [
        "UPDATE customers SET email = lower(trim(email))",
        "UPDATE customers SET email = 'customer-' || id || '@invalid.example' WHERE email IS NULL OR email = ''",
        """CREATE TABLE customers_new (
            id INTEGER PRIMARY KEY,
            email TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            phone TEXT
        )""",
        "INSERT INTO customers_new (id, email, name, phone) SELECT id, email, name, phone FROM customers",
        "DROP TABLE customers",
        "ALTER TABLE customers_new RENAME TO customers",
        "CREATE INDEX idx_customers_phone ON customers(phone)",
    ])


def m4_order_status(conn):
    """orders.status: 'paid' by default, 'refund' for orders with a negative total."""
    _run(conn, [
        "ALTER TABLE orders ADD COLUMN status TEXT NOT NULL DEFAULT 'paid'",
        "UPDATE orders SET status = 'refund' WHERE total_cents < 0",
        "CREATE INDEX idx_orders_status ON orders(status)",
    ])


MIGRATIONS = [
    (1, m1_initial),
    (2, m2_phone),
    (3, m3_email_required),
    (4, m4_order_status),
]


def current_version(conn):
    return conn.execute("PRAGMA user_version").fetchone()[0]


def _apply(conn, version, fn):
    """Run one migration and the version bump in a single explicit transaction.

    The sqlite3 module does not open a transaction before DDL statements, so the transaction is managed by hand
    (isolation_level None + BEGIN/COMMIT/ROLLBACK). Foreign keys are switched off for the migration (table rebuilds
    must not cascade); PRAGMA foreign_keys is a no-op inside a transaction, hence before BEGIN.
    """
    if conn.in_transaction:
        conn.commit()
    saved = conn.isolation_level
    conn.isolation_level = None
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN")
        try:
            fn(conn)
            problems = conn.execute("PRAGMA foreign_key_check").fetchall()
            if problems:
                raise sqlite3.IntegrityError("migration %d breaks foreign keys: %r" % (version, problems[:5]))
            conn.execute("PRAGMA user_version = %d" % version)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.isolation_level = saved


def migrate(conn):
    """Bring the database up to the latest version. Returns the list of versions applied."""
    applied = []
    try:
        current = current_version(conn)
        for version, fn in MIGRATIONS:
            if version <= current:
                continue
            _apply(conn, version, fn)
            applied.append(version)
            current = version
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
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
