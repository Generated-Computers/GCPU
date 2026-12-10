import os
import tempfile
import unittest

from notes import config, db, export, repo, search


class RepoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        db.close()
        config.DB_PATH = os.path.join(self.tmp.name, "test.db")

    def tearDown(self):
        db.close()
        self.tmp.cleanup()

    def test_add_get(self):
        nid = repo.add_note("  Groceries ", "milk, eggs", ["Home", "home", " errands "])
        n = repo.get_note(nid)
        self.assertEqual(n.title, "Groceries")
        self.assertEqual(n.body, "milk, eggs")
        self.assertEqual(n.tags, ["errands", "home"])
        self.assertIsNone(repo.get_note(nid + 100))

    def test_empty_title(self):
        with self.assertRaises(ValueError):
            repo.add_note("   ")

    def test_list_and_tag_filter(self):
        a = repo.add_note("a", tags=["x"])
        b = repo.add_note("b", tags=["y"])
        c = repo.add_note("c", tags=["x", "y"])
        self.assertEqual([n.id for n in repo.list_notes()], [a, b, c])
        self.assertEqual([n.id for n in repo.list_notes("X")], [a, c])

    def test_delete(self):
        nid = repo.add_note("gone", tags=["t"])
        self.assertTrue(repo.delete_note(nid))
        self.assertFalse(repo.delete_note(nid))
        self.assertEqual(repo.list_notes("t"), [])

    def test_search(self):
        repo.add_note("Dentist", "call on Monday")
        repo.add_note("Shopping", "buy MONDAY paper")
        repo.add_note("Other")
        self.assertEqual([n.title for n in search.search("monday")], ["Dentist", "Shopping"])

    def test_export(self):
        self.assertEqual(export.export_markdown(), "# Notes\n\n(no notes)\n")
        repo.add_note("One", "first\n", ["a"])
        repo.add_note("Two")
        self.assertEqual(export.export_markdown(), "# Notes\n\n## One\n\nfirst\n\nTags: a\n\n## Two\n")


if __name__ == "__main__":
    unittest.main()
