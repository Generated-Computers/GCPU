import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from contacts.cli import main


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "c.json")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(["--file", self.path] + list(argv))
        return rc, out.getvalue(), err.getvalue()

    def csv(self, text, name="in.csv"):
        p = os.path.join(self.dir, name)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        return p

    def stored(self):
        if not os.path.exists(self.path):
            return None
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def test_basic_import(self):
        p = self.csv("name,email,phone\nAnn Lee,ann@example.com,555-1\nBob,bob@example.org,\n")
        self.assertEqual(self.run_cli("import", p), (0, "imported 2 contacts\n", ""))
        self.assertEqual(self.stored(), [
            {"name": "Ann Lee", "email": "ann@example.com", "phone": "555-1"},
            {"name": "Bob", "email": "bob@example.org", "phone": ""}])

    def test_header_any_order_case_whitespace_extra_columns(self):
        p = self.csv(" Email ,Notes,NAME\n  cy@example.net , vip,  Cy Twombly \n")
        self.assertEqual(self.run_cli("import", p), (0, "imported 1 contacts\n", ""))
        self.assertEqual(self.stored(), [{"name": "Cy Twombly", "email": "cy@example.net", "phone": ""}])

    def test_appends_after_existing_and_dupes(self):
        self.run_cli("add", "Ann", "ann@example.com", "--phone", "1")
        p = self.csv("name,email,phone\n"
                     "Ann Again,ANN@Example.com,2\n"
                     "Dee,dee@example.com,3\n"
                     "Dee 2, DEE@example.COM ,4\n"
                     "Eve,eve@example.com,5\n")
        rc, out, err = self.run_cli("import", p)
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(out, "skipped duplicate: ANN@Example.com\nskipped duplicate: DEE@example.COM\n"
                              "imported 2 contacts\n")
        self.assertEqual([c["name"] for c in self.stored()], ["Ann", "Dee", "Eve"])
        rc, out, err = self.run_cli("list")
        self.assertEqual(out, "Ann <ann@example.com> 1\nDee <dee@example.com> 3\nEve <eve@example.com> 5\n")

    def test_blank_and_empty_rows_skipped_short_rows(self):
        p = self.csv("name,email,phone\n\nAnn,ann@example.com\n , ,\n,,\nBob,bob@example.com,7\n")
        self.assertEqual(self.run_cli("import", p), (0, "imported 2 contacts\n", ""))
        self.assertEqual(self.stored()[0], {"name": "Ann", "email": "ann@example.com", "phone": ""})
        self.assertEqual(self.stored()[1]["phone"], "7")

    def test_quoted_values(self):
        p = self.csv('name,email\n"Lee, Ann",ann@example.com\n')
        self.assertEqual(self.run_cli("import", p)[0], 0)
        self.assertEqual(self.stored()[0]["name"], "Lee, Ann")

    def test_invalid_email_line_number_nothing_imported(self):
        self.run_cli("add", "Zed", "zed@example.com")
        before = open(self.path, encoding="utf-8").read()
        p = self.csv("name,email\nAnn,ann@example.com\n\nBob, bob-at-example.com \nCy,also bad\n")
        rc, out, err = self.run_cli("import", p)
        self.assertEqual(rc, 1)
        self.assertEqual(err, "error: line 4: invalid email 'bob-at-example.com'\n")
        self.assertEqual(open(self.path, encoding="utf-8").read(), before)

    def test_missing_name(self):
        p = self.csv("name,email\nAnn,ann@example.com\n  ,nobody@example.com\n")
        rc, out, err = self.run_cli("import", p)
        self.assertEqual((rc, err), (1, "error: line 3: missing name\n"))
        self.assertIsNone(self.stored())

    def test_missing_name_checked_before_email(self):
        p = self.csv("email,name\nnot-an-email,\n")
        rc, out, err = self.run_cli("import", p)
        self.assertEqual((rc, err), (1, "error: line 2: missing name\n"))

    def test_invalid_email_reported_even_if_duplicate_like(self):
        self.run_cli("add", "Ann", "ann@example.com")
        p = self.csv("name,email\nAnn,ann@example.com\nBad,bad@\n")
        rc, out, err = self.run_cli("import", p)
        self.assertEqual((rc, err), (1, "error: line 3: invalid email 'bad@'\n"))
        self.assertEqual(len(self.stored()), 1)

    def test_missing_columns(self):
        p = self.csv("Name,phone\nAnn,1\n")
        self.assertEqual(self.run_cli("import", p), (1, "", "error: missing column 'email'\n"))
        p = self.csv("mail,phone\nAnn,1\n", "b.csv")
        self.assertEqual(self.run_cli("import", p), (1, "", "error: missing column 'name'\n"))
        self.assertIsNone(self.stored())

    def test_zero_imported(self):
        self.run_cli("add", "Ann", "ann@example.com")
        p = self.csv("name,email\nAnn,ann@example.com\n")
        self.assertEqual(self.run_cli("import", p), (0, "skipped duplicate: ann@example.com\nimported 0 contacts\n", ""))
        p = self.csv("name,email\n", "h.csv")
        self.assertEqual(self.run_cli("import", p), (0, "imported 0 contacts\n", ""))

    def test_module_entry_point(self):
        p = self.csv("name,email\nAnn,ann@example.com\n")
        r = subprocess.run([sys.executable, "-m", "contacts", "--file", self.path, "import", p],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual((r.returncode, r.stdout), (0, "imported 1 contacts\n"))


if __name__ == "__main__":
    unittest.main()
