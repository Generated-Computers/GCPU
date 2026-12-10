import unittest

from notes.db import Database
from notes.export import export_markdown
from notes.repo import NoteRepository


class RepoTest(unittest.TestCase):
    def setUp(self):
        self.db = Database(":memory:")
        self.repo = NoteRepository(self.db)

    def tearDown(self):
        self.db.close()

    def test_add_get(self):
        nid = self.repo.add("  Groceries ", "milk, eggs", ["Home", "home", " errands "])
        n = self.repo.get(nid)
        self.assertEqual(n.title, "Groceries")
        self.assertEqual(n.body, "milk, eggs")
        self.assertEqual(n.tags, ["errands", "home"])
        self.assertIsNone(self.repo.get(nid + 100))

    def test_empty_title(self):
        with self.assertRaises(ValueError):
            self.repo.add("   ")

    def test_list_and_tag_filter(self):
        a = self.repo.add("a", tags=["x"])
        b = self.repo.add("b", tags=["y"])
        c = self.repo.add("c", tags=["x", "y"])
        self.assertEqual([n.id for n in self.repo.list()], [a, b, c])
        self.assertEqual([n.id for n in self.repo.list("X")], [a, c])

    def test_delete(self):
        nid = self.repo.add("gone", tags=["t"])
        self.assertTrue(self.repo.delete(nid))
        self.assertFalse(self.repo.delete(nid))
        self.assertEqual(self.repo.list("t"), [])

    def test_search(self):
        self.repo.add("Dentist", "call on Monday")
        self.repo.add("Shopping", "buy MONDAY paper")
        self.repo.add("Other")
        self.assertEqual([n.title for n in self.repo.search("monday")], ["Dentist", "Shopping"])

    def test_export(self):
        self.assertEqual(export_markdown(self.repo), "# Notes\n\n(no notes)\n")
        self.repo.add("One", "first\n", ["a"])
        self.repo.add("Two")
        self.assertEqual(export_markdown(self.repo), "# Notes\n\n## One\n\nfirst\n\nTags: a\n\n## Two\n")

    def test_two_databases_are_independent(self):
        with Database(":memory:") as other:
            NoteRepository(other).add("elsewhere")
            self.assertEqual(self.repo.list(), [])


if __name__ == "__main__":
    unittest.main()
