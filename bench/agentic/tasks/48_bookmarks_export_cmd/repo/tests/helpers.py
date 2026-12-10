import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from bmlib.cli import main

SAMPLE = {"next_id": 5, "bookmarks": [
    {"id": 1, "url": "https://docs.python.org/3/", "title": "Python docs", "tags": ["docs", "python"],
     "added": "2024-03-01"},
    {"id": 2, "url": "https://example.com/a,b", "title": "Commas, \"quotes\" and [brackets]", "tags": ["misc"],
     "added": "2024-03-02"},
    {"id": 4, "url": "https://ünicode.example/", "title": "", "tags": [], "added": "2024-03-05"},
]}


class CliCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db = os.path.join(self.dir, "bm.json")
        with open(self.db, "w", encoding="utf-8") as f:
            json.dump(SAMPLE, f)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(["--db", self.db] + list(argv))
        return rc, out.getvalue(), err.getvalue()
