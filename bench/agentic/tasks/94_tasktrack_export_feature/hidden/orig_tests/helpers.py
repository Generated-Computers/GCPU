"""Shared test helpers: a temporary task file with sample tasks and a way to run the CLI in-process."""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tasktrack.cli import main  # noqa: E402

SAMPLE = {
    "next_id": 5,
    "tasks": [
        {"id": 3, "title": "Write release notes", "status": "open", "due": "2024-03-01", "tags": ["docs"]},
        {"id": 1, "title": "Fix login bug", "status": "done", "due": None, "tags": ["bug", "auth"]},
        {"id": 4, "title": "Plan Q2, budget", "status": "open", "due": "2024-02-01", "tags": []},
        {"id": 2, "title": "Update dependencies", "status": "open", "due": None, "tags": ["chore"]},
    ],
}


class StoreCase(unittest.TestCase):
    """Each test gets its own copy of SAMPLE in self.path."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "tasks.json")
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(SAMPLE, f)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def run_cli(self, *argv):
        """Run `tasktrack --store self.path ARGV...`; returns (exit code, stdout text)."""
        out = io.StringIO()
        rc = main(["--store", self.path] + list(argv), out=out)
        return rc, out.getvalue()

    def stored(self):
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)
