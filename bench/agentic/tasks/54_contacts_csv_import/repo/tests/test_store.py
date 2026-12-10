import os
import shutil
import tempfile
import unittest

from contacts import ContactStore, StoreError, valid_email


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "c.json")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_add_and_reload(self):
        s = ContactStore(self.path)
        s.add(" Ann Lee ", "Ann@Example.com", "555-1234")
        s.save()
        s2 = ContactStore(self.path)
        self.assertEqual(s2.contacts, [{"name": "Ann Lee", "email": "Ann@Example.com", "phone": "555-1234"}])

    def test_duplicate_email_case_insensitive(self):
        s = ContactStore(self.path)
        s.add("Ann", "ann@example.com")
        with self.assertRaises(StoreError):
            s.add("Other Ann", "ANN@example.com")

    def test_invalid(self):
        s = ContactStore(self.path)
        with self.assertRaises(StoreError):
            s.add("Bob", "bob-at-example.com")
        with self.assertRaises(StoreError):
            s.add("  ", "bob@example.com")

    def test_valid_email(self):
        self.assertTrue(valid_email("a.b@c.io"))
        for bad in ["a@b", "a b@c.de", "@c.de", "a@@c.de", ""]:
            self.assertFalse(valid_email(bad), bad)

    def test_find(self):
        s = ContactStore(self.path)
        s.add("Ann Lee", "ann@example.com")
        s.add("Bob Ray", "bob@ray.org")
        self.assertEqual([c["name"] for c in s.find("RAY")], ["Bob Ray"])


if __name__ == "__main__":
    unittest.main()
