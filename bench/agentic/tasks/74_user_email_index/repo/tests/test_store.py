import unittest

from members import store


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.conn = store.connect(":memory:")
        store.add_member(self.conn, "Ada@Example.org", "Ada Lovelace", "2025-03-01")
        store.add_member(self.conn, " grace@example.org ", "Grace Hopper", "2025-06-15")

    def tearDown(self):
        self.conn.close()

    def test_find_case_insensitive(self):
        m = store.find_by_email(self.conn, "ada@EXAMPLE.org")
        self.assertEqual(m, {"id": 1, "email": "Ada@Example.org", "name": "Ada Lovelace", "joined": "2025-03-01"})

    def test_find_strips_whitespace(self):
        self.assertEqual(store.find_by_email(self.conn, "  GRACE@example.org\n")["id"], 2)

    def test_find_missing(self):
        self.assertIsNone(store.find_by_email(self.conn, "alan@example.org"))

    def test_list_since(self):
        self.assertEqual([m["id"] for m in store.list_members(self.conn, since="2025-04-01")], [2])

    def test_init_db_twice(self):
        store.init_db(self.conn)
        self.assertEqual(len(store.list_members(self.conn)), 2)


if __name__ == "__main__":
    unittest.main()
