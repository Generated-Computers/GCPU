import os
import re
import sqlite3
import tempfile
import unittest

from members import store

OLD_SCHEMA = """
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL,
    name TEXT NOT NULL,
    joined TEXT NOT NULL
);
"""
STEP = 10


def big_db(n=20000):
    conn = store.connect(":memory:")
    conn.executemany("INSERT INTO users (email, name, joined) VALUES (?, ?, ?)",
                     (("User%05d@Example.COM" % i, "User %d" % i, "2025-01-01") for i in range(n)))
    conn.commit()
    return conn


def vm_steps(conn, fn):
    """Approximate number of SQLite VM instructions executed while running fn()."""
    calls = [0]

    def tick():
        calls[0] += 1
        return 0
    conn.set_progress_handler(tick, STEP)
    try:
        result = fn()
    finally:
        conn.set_progress_handler(None, STEP)
    return result, calls[0] * STEP


class HiddenIndexTest(unittest.TestCase):
    def index_sql(self, conn):
        row = conn.execute("SELECT tbl_name, sql FROM sqlite_master WHERE type = 'index' "
                           "AND name = 'idx_users_email_lower'").fetchone()
        self.assertIsNotNone(row, "index idx_users_email_lower does not exist after init_db")
        self.assertEqual(row[0], "users")
        self.assertIn("lower(email)", re.sub(r"\s+", "", row[1]).lower().replace('"', "").replace("`", ""),
                      "idx_users_email_lower is not an index on lower(email): %s" % row[1])
        return row[1]

    def test_index_created_on_new_db(self):
        conn = store.connect(":memory:")
        self.index_sql(conn)
        store.init_db(conn)
        store.init_db(conn)
        self.index_sql(conn)

    def test_lookup_uses_index(self):
        conn = big_db()
        m, steps = vm_steps(conn, lambda: store.find_by_email(conn, " user12345@example.com "))
        self.assertEqual(m, {"id": 12346, "email": "User12345@Example.COM", "name": "User 12345",
                             "joined": "2025-01-01"})
        self.assertLess(steps, 3000, "find_by_email still scans the table (%d VM steps for one lookup)" % steps)
        m, steps = vm_steps(conn, lambda: store.find_by_email(conn, "nobody@example.com"))
        self.assertIsNone(m)
        self.assertLess(steps, 3000, "a lookup of a missing email scans the table (%d VM steps)" % steps)
        # sanity: a full scan is far more expensive than the limit above
        _, scan = vm_steps(conn, lambda: conn.execute("SELECT count(*) FROM users WHERE name = 'x'").fetchone())
        self.assertGreater(scan, 30000)

    def test_behaviour(self):
        conn = store.connect(":memory:")
        store.add_member(conn, "MiXeD@Example.org", "First", "2024-01-01")
        store.add_member(conn, "other@example.org", "Other", "2024-02-01")
        store.add_member(conn, "mixed@example.ORG", "Second", "2024-03-01")
        self.assertEqual(store.find_by_email(conn, "mixed@example.org"),
                         {"id": 1, "email": "MiXeD@Example.org", "name": "First", "joined": "2024-01-01"})
        self.assertEqual(store.find_by_email(conn, "\tOTHER@EXAMPLE.ORG ")["name"], "Other")
        self.assertIsNone(store.find_by_email(conn, "mixed@example"))
        self.assertIsNone(store.find_by_email(conn, "%"))

    def test_existing_database_gets_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "old.db")
            raw = sqlite3.connect(path)
            raw.executescript(OLD_SCHEMA)
            raw.executemany("INSERT INTO users (email, name, joined) VALUES (?, ?, ?)",
                            [("Old@Example.org", "Old Timer", "2019-05-05"), ("b@example.org", "B", "2020-01-01")])
            raw.commit()
            raw.close()
            for _ in range(2):
                conn = store.connect(path)
                self.index_sql(conn)
                self.assertEqual(store.find_by_email(conn, "old@example.ORG")["name"], "Old Timer")
                self.assertEqual(len(store.list_members(conn)), 2)
                conn.close()


if __name__ == "__main__":
    unittest.main()
