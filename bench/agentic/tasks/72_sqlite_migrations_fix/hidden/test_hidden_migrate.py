import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import shopdb.migrate as M

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)


def load(path):
    conn = sqlite3.connect(":memory:")
    with open(path, encoding="utf-8") as f:
        conn.executescript(f.read())
    conn.execute("PRAGMA foreign_keys = ON")  # the application always enables foreign keys
    return conn


def rows(conn, table):
    return conn.execute("SELECT * FROM %s ORDER BY id" % table).fetchall()


def master(conn):
    return sorted(conn.execute("SELECT type, name, tbl_name FROM sqlite_master").fetchall())


def schema(conn):
    out = {"master": master(conn)}
    for t in ["customers", "orders"]:
        out[t + ".columns"] = conn.execute("PRAGMA table_info(%s)" % t).fetchall()
        out[t + ".fks"] = conn.execute("PRAGMA foreign_key_list(%s)" % t).fetchall()
        idx = []
        for r in conn.execute("PRAGMA index_list(%s)" % t).fetchall():
            cols = [c[2] for c in conn.execute("PRAGMA index_info(%s)" % r[1]).fetchall()]
            idx.append((r[1], r[2], cols))
        out[t + ".indexes"] = sorted(idx)
    return out


WANT_INDEXES = {("idx_customers_phone", "customers", "phone"), ("idx_orders_customer", "orders", "customer_id"),
                ("idx_orders_status", "orders", "status")}


def named_indexes(conn):
    out = set()
    for name, table in conn.execute("SELECT name, tbl_name FROM sqlite_master WHERE type = 'index' "
                                    "AND name NOT LIKE 'sqlite_autoindex%'"):
        cols = ",".join(c[2] for c in conn.execute("PRAGMA index_info(%s)" % name).fetchall())
        out.add((name, table, cols))
    return out


def fresh_schema():
    conn = sqlite3.connect(":memory:")
    M.migrate(conn)
    s = schema(conn)
    conn.close()
    return s


def expected(pre_customers, pre_orders):
    cust = []
    for r in pre_customers:
        cid, name, email = r[0], r[1], r[2]
        phone = r[3] if len(r) > 3 else None
        e = (email or "").strip().lower() or "customer-%d@invalid.example" % cid
        cust.append((cid, e, name, phone))
    orders = [tuple(o) + ("refund" if o[2] < 0 else "paid",) for o in pre_orders]
    return cust, orders


class Upgrades(unittest.TestCase):
    def check_upgrade(self, fixture, want_applied):
        conn = load(os.path.join(WS, "fixtures", fixture))
        pre_c, pre_o = rows(conn, "customers"), rows(conn, "orders")
        self.assertEqual(M.migrate(conn), want_applied)
        want_c, want_o = expected(pre_c, pre_o)
        self.assertEqual(rows(conn, "customers"), want_c, "customers after upgrading " + fixture)
        self.assertEqual(rows(conn, "orders"), want_o, "orders after upgrading " + fixture)
        self.assertEqual(M.current_version(conn), 4)
        self.assertEqual(schema(conn), fresh_schema(), "schema after upgrading %s differs from a fresh db" % fixture)
        self.assertEqual(named_indexes(conn), WANT_INDEXES, "indexes after upgrading " + fixture)
        self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1, "foreign keys must be on")
        with self.assertRaises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO orders (customer_id, total_cents, placed_at) VALUES (999, 1, 'x')")
        # second run: nothing to do, nothing changes
        before = (rows(conn, "customers"), rows(conn, "orders"), schema(conn))
        self.assertEqual(M.migrate(conn), [])
        self.assertEqual((rows(conn, "customers"), rows(conn, "orders"), schema(conn)), before)
        conn.close()

    def test_upgrade_v1(self):
        self.check_upgrade("shop_v1.sql", [2, 3, 4])

    def test_upgrade_v2(self):
        self.check_upgrade("shop_v2.sql", [3, 4])

    def test_fresh_twice(self):
        conn = sqlite3.connect(":memory:")
        self.assertEqual(M.migrate(conn), [1, 2, 3, 4])
        self.assertEqual(M.migrate(conn), [])
        self.assertEqual(M.current_version(conn), 4)
        self.assertEqual(named_indexes(conn), WANT_INDEXES, "indexes of a fresh database")


class Atomicity(unittest.TestCase):
    def test_injected_failure_rolls_back(self):
        conn = load(os.path.join(WS, "fixtures", "shop_v2.sql"))
        M.migrate(conn)
        before = (rows(conn, "customers"), rows(conn, "orders"), schema(conn))

        def m5_broken(c):
            c.execute("CREATE TABLE junk (x INTEGER)")
            c.execute("INSERT INTO junk VALUES (1)")
            c.execute("UPDATE customers SET name = 'X'")
            c.execute("ALTER TABLE orders ADD COLUMN extra TEXT")
            raise RuntimeError("boom")

        def m5_good(c):
            c.execute("CREATE TABLE audit (id INTEGER PRIMARY KEY, what TEXT)")
            c.execute("INSERT INTO audit (what) VALUES ('ok')")

        M.MIGRATIONS.append((5, m5_broken))
        try:
            with self.assertRaises(RuntimeError):
                M.migrate(conn)
        finally:
            M.MIGRATIONS.remove((5, m5_broken))
        self.assertEqual(M.current_version(conn), 4)
        self.assertEqual((rows(conn, "customers"), rows(conn, "orders"), schema(conn)), before,
                         "a failed migration left changes behind")
        self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1, "foreign keys must be on after a failure")
        M.MIGRATIONS.append((5, m5_good))
        try:
            self.assertEqual(M.migrate(conn), [5])
        finally:
            M.MIGRATIONS.remove((5, m5_good))
        self.assertEqual(M.current_version(conn), 5)
        self.assertEqual(conn.execute("SELECT what FROM audit").fetchall(), [("ok",)])

    def test_real_failure_rolls_back(self):
        conn = load(os.path.join(HERE, "shop_v2_dupes.sql"))
        before = (rows(conn, "customers"), rows(conn, "orders"), schema(conn))
        with self.assertRaises(sqlite3.IntegrityError):
            M.migrate(conn)
        self.assertEqual(M.current_version(conn), 2)
        self.assertEqual((rows(conn, "customers"), rows(conn, "orders"), schema(conn)), before,
                         "the failed migration 3 left changes behind")
        self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)


class Cli(unittest.TestCase):
    def test_cli_on_file(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "shop.db")
            conn = sqlite3.connect(db)
            with open(os.path.join(WS, "fixtures", "shop_v1.sql")) as f:
                conn.executescript(f.read())
            conn.close()
            run = lambda: subprocess.run([sys.executable, "-m", "shopdb.migrate", db], cwd=WS, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
            p = run()
            self.assertEqual((p.returncode, p.stdout), (0, "%s: version 1 -> 4\n" % db), p.stderr)
            p = run()
            self.assertEqual((p.returncode, p.stdout), (0, "%s: up to date (version 4)\n" % db), p.stderr)
            conn = sqlite3.connect(db)
            self.assertEqual(conn.execute("SELECT count(*) FROM orders").fetchone()[0], 6)
            self.assertEqual(conn.execute("SELECT name FROM customers WHERE id = 3").fetchone()[0], "Grace Hopper")
            conn.close()


if __name__ == "__main__":
    unittest.main()
