import sqlite3
import unittest

from shopdb.migrate import MIGRATIONS, current_version, migrate


class FreshDatabase(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")

    def tearDown(self):
        self.conn.close()

    def test_migrates_to_latest(self):
        self.assertEqual(migrate(self.conn), [v for v, _ in MIGRATIONS])
        self.assertEqual(current_version(self.conn), MIGRATIONS[-1][0])

    def test_final_schema(self):
        migrate(self.conn)
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(customers)")]
        self.assertEqual(cols, ["id", "email", "name", "phone"])
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(orders)")]
        self.assertEqual(cols, ["id", "customer_id", "total_cents", "placed_at", "status"])
        c = self.conn
        c.execute("INSERT INTO customers (id, email, name) VALUES (1, 'a@b.c', 'A')")
        c.execute("INSERT INTO orders (customer_id, total_cents, placed_at) VALUES (1, 5, '2026-01-01T00:00:00')")
        self.assertEqual(c.execute("SELECT status FROM orders").fetchone()[0], "paid")
        with self.assertRaises(sqlite3.IntegrityError):
            c.execute("INSERT INTO customers (id, email, name) VALUES (2, NULL, 'B')")
        with self.assertRaises(sqlite3.IntegrityError):
            c.execute("INSERT INTO orders (customer_id, total_cents, placed_at) VALUES (99, 1, 'x')")


if __name__ == "__main__":
    unittest.main()
