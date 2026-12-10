import io
import json
import os
import shutil
import tempfile
import unittest
from collections import OrderedDict
from contextlib import redirect_stderr, redirect_stdout

from bmlib.cli import main

SAMPLE = {"next_id": 7, "bookmarks": [
    {"id": 1, "url": "https://docs.python.org/3/", "title": "Python docs", "tags": ["docs", "python"],
     "added": "2024-03-01"},
    {"id": 2, "url": "https://example.com/a,b", "title": "Commas, \"quotes\" and [brackets]", "tags": ["misc"],
     "added": "2024-03-02"},
    {"id": 4, "url": "https://ünicode.example/", "title": "", "tags": [], "added": "2024-03-05"},
    {"id": 6, "url": "https://peps.python.org/pep-0008/", "title": "PEP 8 – Style Guide",
     "tags": ["python", "style"], "added": "2024-04-10"},
]}

EXP_ITEMS = [OrderedDict([("id", b["id"]), ("url", b["url"]), ("title", b["title"]), ("tags", b["tags"]),
                          ("added", b["added"])]) for b in SAMPLE["bookmarks"]]

EXP_CSV = (
    "id,url,title,tags,added\n"
    "1,https://docs.python.org/3/,Python docs,docs;python,2024-03-01\n"
    "2,\"https://example.com/a,b\",\"Commas, \"\"quotes\"\" and [brackets]\",misc,2024-03-02\n"
    "4,https://ünicode.example/,,,2024-03-05\n"
    "6,https://peps.python.org/pep-0008/,PEP 8 – Style Guide,python;style,2024-04-10\n")

EXP_MD = (
    "# Bookmarks\n"
    "\n"
    "- [Python docs](https://docs.python.org/3/) #docs #python\n"
    "- [Commas, \"quotes\" and \\[brackets\\]](https://example.com/a,b) #misc\n"
    "- [https://ünicode.example/](https://ünicode.example/)\n"
    "- [PEP 8 – Style Guide](https://peps.python.org/pep-0008/) #python #style\n")


class ExportCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db = os.path.join(self.dir, "bm.json")
        with open(self.db, "w", encoding="utf-8") as f:
            json.dump(SAMPLE, f, ensure_ascii=False)
        self.cwd = os.getcwd()
        os.chdir(self.dir)

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.dir)

    def run_cli(self, *argv, db=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                rc = main(["--db", db or self.db] + list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()


class HiddenFormats(ExportCase):
    def test_json_default(self):
        rc, out, err = self.run_cli("export")
        self.assertEqual(rc, 0, err)
        self.assertEqual(out, json.dumps(EXP_ITEMS, indent=2, ensure_ascii=False) + "\n")
        got = json.loads(out, object_pairs_hook=OrderedDict)
        self.assertEqual([list(d) for d in got], [["id", "url", "title", "tags", "added"]] * 4)

    def test_json_explicit(self):
        self.assertEqual(self.run_cli("export", "--format", "json")[1],
                         json.dumps(EXP_ITEMS, indent=2, ensure_ascii=False) + "\n")

    def test_csv(self):
        rc, out, err = self.run_cli("export", "--format", "csv")
        self.assertEqual((rc, out), (0, EXP_CSV))

    def test_md(self):
        rc, out, err = self.run_cli("export", "--format", "md")
        self.assertEqual((rc, out), (0, EXP_MD))


class HiddenTag(ExportCase):
    def test_tag_filter_json(self):
        rc, out, err = self.run_cli("export", "--tag", "PYTHON")
        self.assertEqual(rc, 0)
        self.assertEqual([d["id"] for d in json.loads(out)], [1, 6])

    def test_tag_filter_csv_md(self):
        rc, out, err = self.run_cli("export", "--format", "csv", "--tag", "style")
        self.assertEqual(out, "id,url,title,tags,added\n" + EXP_CSV.splitlines(True)[-1])
        rc, out, err = self.run_cli("export", "--format", "md", "--tag", "misc")
        self.assertEqual(out, "# Bookmarks\n\n" + EXP_MD.splitlines(True)[3])

    def test_unknown_tag(self):
        rc, out, err = self.run_cli("export", "--tag", "Nope")
        self.assertEqual((rc, out, err), (1, "", "error: no bookmarks with tag 'nope'\n"))

    def test_unknown_tag_no_file(self):
        rc, out, err = self.run_cli("export", "--format", "csv", "--tag", "nope", "-o", "out.csv")
        self.assertEqual((rc, out, err), (1, "", "error: no bookmarks with tag 'nope'\n"))
        self.assertFalse(os.path.exists("out.csv"))

    def test_invalid_tag(self):
        rc, out, err = self.run_cli("export", "--tag", "bad tag")
        self.assertEqual((rc, out, err), (1, "", "error: invalid tag 'bad tag'\n"))


class HiddenOutput(ExportCase):
    def test_output_file_csv(self):
        rc, out, err = self.run_cli("export", "--format", "csv", "-o", "out.csv")
        self.assertEqual((rc, out), (0, "exported 4 bookmarks to out.csv\n"))
        with open(os.path.join(self.dir, "out.csv"), "rb") as f:
            self.assertEqual(f.read(), EXP_CSV.encode("utf-8"))

    def test_output_file_long_option_json_tag(self):
        target = os.path.join(self.dir, "sub.json")
        rc, out, err = self.run_cli("export", "--tag", "docs", "--output", target)
        self.assertEqual((rc, out), (0, "exported 1 bookmarks to %s\n" % target))
        with open(target, encoding="utf-8") as f:
            self.assertEqual(json.load(f), [EXP_ITEMS[0]])

    def test_output_md(self):
        rc, out, err = self.run_cli("export", "--format", "md", "-o", "b.md")
        self.assertEqual((rc, out), (0, "exported 4 bookmarks to b.md\n"))
        with open("b.md", "rb") as f:
            self.assertEqual(f.read(), EXP_MD.encode("utf-8"))


class HiddenEmpty(ExportCase):
    def test_empty(self):
        db = os.path.join(self.dir, "empty.json")
        self.assertEqual(self.run_cli("export", db=db)[:2], (0, "[]\n"))
        self.assertEqual(self.run_cli("export", "--format", "csv", db=db)[:2], (0, "id,url,title,tags,added\n"))
        self.assertEqual(self.run_cli("export", "--format", "md", db=db)[:2], (0, "# Bookmarks\n\n"))
        rc, out, err = self.run_cli("export", "--format", "md", "-o", "e.md", db=db)
        self.assertEqual((rc, out), (0, "exported 0 bookmarks to e.md\n"))


if __name__ == "__main__":
    unittest.main()
