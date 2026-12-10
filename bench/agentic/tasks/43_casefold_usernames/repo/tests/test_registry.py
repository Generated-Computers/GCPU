import json
import os
import tempfile
import unittest

from accounts import DuplicateUser, InvalidUsername, Registry, UnknownUser, search, storage


class RegistryTests(unittest.TestCase):
    def test_register_and_get(self):
        r = Registry()
        r.register("  Alice ", "alice@example.org")
        self.assertEqual(r.get("alice").display, "Alice")
        self.assertIn("ALICE", r)

    def test_duplicate_case(self):
        r = Registry()
        r.register("Bob", "b@example.org")
        with self.assertRaises(DuplicateUser):
            r.register("BOB", "b2@example.org")

    def test_invalid(self):
        r = Registry()
        for bad in ["", "   ", "a b", "x" * 33]:
            with self.assertRaises(InvalidUsername):
                r.register(bad, "x@example.org")

    def test_rename_and_remove(self):
        r = Registry()
        r.register("carol", "c@example.org")
        r.rename("CAROL", "Carol")
        self.assertEqual(r.get("carol").display, "Carol")
        r.remove("Carol")
        with self.assertRaises(UnknownUser):
            r.get("carol")

    def test_search(self):
        r = Registry()
        for n in ["Dave", "david", "Eve"]:
            r.register(n, n + "@example.org")
        self.assertEqual([u.display for u in search(r, "DAV")], ["Dave", "david"])

    def test_storage_roundtrip(self):
        r = Registry()
        r.register("Frank", "f@example.org")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "u.json")
            storage.save(r, p)
            with open(p, encoding="utf-8") as f:
                self.assertEqual(json.load(f)["users"][0]["name"], "Frank")
            self.assertEqual(storage.load(p).get("frank").email, "f@example.org")


if __name__ == "__main__":
    unittest.main()
