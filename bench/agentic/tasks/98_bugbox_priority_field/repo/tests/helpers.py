"""Shared helpers for the CLI tests: a temporary database and an in-process runner."""
import io
import os
import shutil
import tempfile
import unittest

from bugbox.cli import main

SAMPLE = [
    '{"id": 1, "title": "Login fails", "status": "open", "assignee": "ann", "labels": ["bug"]}',
    '{"id": 2, "title": "Dark mode", "status": "closed", "assignee": null, "labels": ["feature", "ui"]}',
    '{"id": 3, "title": "Add docs", "status": "open", "assignee": "bob", "labels": []}',
]


class CliCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db = os.path.join(self.dir, "issues.jsonl")
        with open(self.db, "w") as fh:
            fh.write("\n".join(SAMPLE) + "\n")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        rc = main(["--db", self.db] + list(argv), out=out, err=err)
        return rc, out.getvalue(), err.getvalue()

    def db_text(self):
        with open(self.db) as fh:
            return fh.read()
