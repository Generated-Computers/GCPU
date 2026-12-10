import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from accounts import DuplicateUser, Registry, canonical, search, storage
from accounts.__main__ import main


class HiddenCanonical(unittest.TestCase):
    def test_canonical_rule(self):
        import unicodedata
        for name in ["Straße", "STRASSE", "ｊｏｈｎ", "Ｊohn", "Jose\u0301", "José", "ΣΟΦΟΣ", "σοφος", "\ufb01ona",
                     "  MiXeD  ", "Ⅻ", "x\u00b2"]:
            self.assertEqual(canonical(name), unicodedata.normalize("NFKC", name.strip()).casefold(), name)

    def test_equal_keys(self):
        pairs = [("Straße", "STRASSE"), ("john", "ｊｏｈｎ"), ("Jose\u0301", "José"), ("ΣΟΦΟΣ", "σοφοσ"),
                 ("\ufb01ona", "FIONA"), ("ＪＯＳＥ\u0301", "josé")]
        for a, b in pairs:
            self.assertEqual(canonical(a), canonical(b), (a, b))


class HiddenRegistry(unittest.TestCase):
    def test_duplicates_rejected(self):
        pairs = [("Straße", "STRASSE"), ("john", "ｊｏｈｎ"), ("José", "Jose\u0301"), ("ΣΟΦΟΣ", "σοφοσ"),
                 ("\ufb01ona", "Fiona")]
        for a, b in pairs:
            r = Registry()
            r.register(a, "a@example.org")
            with self.assertRaises(DuplicateUser, msg=(a, b)):
                r.register(b, "b@example.org")
            self.assertEqual(len(r), 1)

    def test_lookup_any_form(self):
        r = Registry()
        r.register("Straße", "s@example.org")
        r.register("ｊｏｈｎ", "j@example.org")
        self.assertEqual(r.get("STRASSE").display, "Straße")
        self.assertEqual(r.get("strasse").email, "s@example.org")
        self.assertEqual(r.get("John").display, "ｊｏｈｎ")
        self.assertIn("JOHN", r)
        r.rename("JOHN", "John")
        self.assertEqual(r.get("ｊｏｈｎ").display, "John")
        r.remove("STRASSE")
        self.assertNotIn("Straße", r)

    def test_storage_load_rebuilds_index(self):
        r = Registry()
        r.register("Straße", "s@example.org")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "u.json")
            storage.save(r, p)
            r2 = storage.load(p)
            self.assertEqual(r2.get("STRASSE").display, "Straße")
            with self.assertRaises(DuplicateUser):
                r2.register("strasse", "x@example.org")


class HiddenSearch(unittest.TestCase):
    def setUp(self):
        self.r = Registry()
        for n in ["Straße", "Strand", "ｊｏｈｎ", "Johanna", "José", "Ole"]:
            self.r.register(n, "x@example.org")

    def names(self, text):
        return [u.display for u in search(self.r, text)]

    def test_search_casefold(self):
        self.assertEqual(self.names("strasse"), ["Straße"])
        self.assertEqual(self.names("STRA"), ["Strand", "Straße"])
        self.assertEqual(self.names("ss"), ["Straße"])

    def test_search_nfkc(self):
        self.assertEqual(self.names("joh"), ["Johanna", "ｊｏｈｎ"])
        self.assertEqual(self.names("ＪＯＨ"), ["Johanna", "ｊｏｈｎ"])
        self.assertEqual(self.names("se\u0301"), ["José"])
        self.assertEqual(self.names("  OLE "), ["Ole"])


class HiddenCli(unittest.TestCase):
    def run_cli(self, db, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(["--db", db] + list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "users.json")
            self.assertEqual(self.run_cli(db, "add", "Straße", "s@example.org")[0], 0)
            rc, out, err = self.run_cli(db, "add", "STRASSE", "t@example.org")
            self.assertEqual(rc, 1)
            self.assertIn("taken", err)
            self.assertEqual(self.run_cli(db, "show", "strasse")[1], "Straße <s@example.org>\n")
            self.assertEqual(self.run_cli(db, "search", "SS")[1], "Straße\n")


if __name__ == "__main__":
    unittest.main()
