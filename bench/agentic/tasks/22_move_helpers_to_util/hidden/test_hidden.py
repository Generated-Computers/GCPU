import importlib
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout


class Hidden(unittest.TestCase):
    def test_new_module(self):
        text = importlib.import_module("notesapp.util.text")
        self.assertEqual(text.slugify("Hello, World!"), "hello-world")
        self.assertEqual(text.truncate("abcdefghij", width=8), "abcde...")
        self.assertEqual(text.parse_tags("a, B ,a,,c"), ["a", "b", "c"])
        self.assertEqual(text.format_date("2026-03-01T08:00:00"), "2026-03-01")

    def test_package_reexports(self):
        import notesapp.util as util
        import notesapp.util.text as text
        for name in ("slugify", "truncate", "parse_tags", "format_date"):
            self.assertIs(getattr(util, name), getattr(text, name), name)

    def test_old_module_gone(self):
        with self.assertRaises(ImportError):
            importlib.import_module("notesapp.helpers")

    def test_everything_still_works(self):
        from notesapp import cli
        from notesapp.models import Note
        from notesapp.render import render_list
        from notesapp.store import NoteStore
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "n.json")
            store = NoteStore(path)
            self.assertEqual(store.add(Note("Plan trip!", tags="Travel,travel")), "plan-trip")
            self.assertEqual(store.add(Note("Plan  trip")), "plan-trip-2")
            store.save()
            self.assertEqual(len(NoteStore(path).by_tag("TRAVEL")), 1)
            out = io.StringIO()
            with redirect_stdout(out):
                cli.main([path, "add", "A rather long title for a note", "--tags", "x", "--date", "2026-05-06"])
                cli.main([path, "list", "--tag", "x", "--width", "12"])
            self.assertEqual(out.getvalue(), "a-rather-long-title-for-a-note\n2026-05-06  A rather...  #x\n")
            self.assertEqual(render_list([Note("Z", created="2026-01-02"), Note("Y", created="2026-01-01")]),
                             "2026-01-01  Y\n2026-01-02  Z")


if __name__ == "__main__":
    unittest.main()
