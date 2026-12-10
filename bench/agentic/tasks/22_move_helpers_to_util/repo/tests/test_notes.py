import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from notesapp import cli
from notesapp.models import Note
from notesapp.render import render_list
from notesapp.store import NoteStore


class TestNotes(unittest.TestCase):
    def test_note(self):
        n = Note("  Buy Milk ", tags="Home, errands", created="2026-03-01")
        self.assertEqual(n.slug, "buy-milk")
        self.assertEqual(n.tags, ["home", "errands"])
        self.assertEqual(Note.from_dict(n.to_dict()).to_dict(), n.to_dict())

    def test_store_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "notes.json")
            store = NoteStore(path)
            self.assertEqual(store.add(Note("Buy milk", tags="home")), "buy-milk")
            self.assertEqual(store.add(Note("Buy milk")), "buy-milk-2")
            store.save()
            again = NoteStore(path)
            self.assertEqual(sorted(again.notes), ["buy-milk", "buy-milk-2"])
            self.assertEqual([n.title for n in again.by_tag("HOME")], ["Buy milk"])

    def test_render(self):
        notes = [Note("Second", created="2026-03-02", tags="b"), Note("First", created="2026-03-01")]
        self.assertEqual(render_list(notes), "2026-03-01  First\n2026-03-02  Second  #b")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "n.json")
            out = io.StringIO()
            with redirect_stdout(out):
                cli.main([path, "add", "Call Bob", "--tags", "work", "--date", "2026-04-05"])
                cli.main([path, "list", "--tag", "work"])
            self.assertEqual(out.getvalue(), "call-bob\n2026-04-05  Call Bob  #work\n")


if __name__ == "__main__":
    unittest.main()
