"""Hidden behaviour tests for `tasktrack export` (run from /workspace)."""
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA = {
    "next_id": 12,
    "tasks": [
        {"id": 7, "title": "Café menu, v2", "status": "open", "due": "2024-04-30", "tags": ["food", "design"]},
        {"id": 2, "title": "Say \"hi\" to Bob", "status": "done", "due": None, "tags": []},
        {"id": 11, "title": "Rotate keys", "status": "open", "tags": ["ops"]},
        {"id": 5, "title": "Archive Q1", "status": "done", "due": "2024-03-31", "tags": ["ops", "finance", "q1"]},
        {"id": 9, "title": "Plain task", "status": "open", "due": None, "tags": ["x;y"]},
    ],
}
FIELDS = ["id", "title", "status", "due", "tags"]
ROWS = {
    2: ["2", "Say \"hi\" to Bob", "done", "", ""],
    5: ["5", "Archive Q1", "done", "2024-03-31", "ops;finance;q1"],
    7: ["7", "Café menu, v2", "open", "2024-04-30", "food;design"],
    9: ["9", "Plain task", "open", "", "x;y"],
    11: ["11", "Rotate keys", "open", "", "ops"],
}
OBJS = {
    2: {"id": 2, "title": "Say \"hi\" to Bob", "status": "done", "due": None, "tags": []},
    5: {"id": 5, "title": "Archive Q1", "status": "done", "due": "2024-03-31", "tags": ["ops", "finance", "q1"]},
    7: {"id": 7, "title": "Café menu, v2", "status": "open", "due": "2024-04-30", "tags": ["food", "design"]},
    9: {"id": 9, "title": "Plain task", "status": "open", "due": None, "tags": ["x;y"]},
    11: {"id": 11, "title": "Rotate keys", "status": "open", "due": None, "tags": ["ops"]},
}
OPEN, DONE, ALL = [7, 9, 11], [2, 5], [2, 5, 7, 9, 11]


def parse_csv(text):
    rows = list(csv.reader(io.StringIO(text)))
    while rows and rows[-1] == []:
        rows.pop()
    return rows


class ExportHidden(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.store = os.path.join(self.dir, "store.json")
        with open(self.store, "w", encoding="utf-8") as f:
            json.dump(DATA, f, ensure_ascii=False)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def cli(self, *argv, store_env=True, store=None):
        env = dict(os.environ, PYTHONPATH=ROOT, PYTHONIOENCODING="utf-8")
        env.pop("TASKTRACK_STORE", None)
        if store_env:
            env["TASKTRACK_STORE"] = store or self.store
        r = subprocess.run([sys.executable, "-m", "tasktrack"] + list(argv), cwd=self.dir, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        return r.returncode, r.stdout.decode("utf-8"), r.stderr.decode("utf-8", "replace")

    def test_csv_all_default_status(self):
        rc, out, err = self.cli("export", "--format", "csv")
        self.assertEqual(rc, 0, err)
        self.assertEqual(parse_csv(out), [FIELDS] + [ROWS[i] for i in ALL])

    def test_csv_with_store_option(self):
        rc, out, err = self.cli("--store", self.store, "export", "--format", "csv", "--status", "done",
                                store_env=False)
        self.assertEqual(rc, 0, err)
        self.assertEqual(parse_csv(out), [FIELDS] + [ROWS[i] for i in DONE])

    def test_csv_open(self):
        rc, out, err = self.cli("export", "--status", "open", "--format", "csv")
        self.assertEqual(rc, 0, err)
        self.assertEqual(parse_csv(out), [FIELDS] + [ROWS[i] for i in OPEN])

    def test_json_all(self):
        rc, out, err = self.cli("export", "--format", "json")
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out), [OBJS[i] for i in ALL])

    def test_json_status(self):
        for status, ids in (("open", OPEN), ("done", DONE), ("all", ALL)):
            rc, out, err = self.cli("export", "--format", "json", "--status", status)
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out), [OBJS[i] for i in ids], status)

    def test_output_file_csv(self):
        target = os.path.join(self.dir, "sub dir", "tasks.csv")
        os.mkdir(os.path.dirname(target))
        rc, out, err = self.cli("export", "--format", "csv", "--output", target)
        self.assertEqual(rc, 0, err)
        self.assertEqual(out.strip(), "", "nothing should be printed when --output is given")
        with open(target, encoding="utf-8", newline="") as f:
            self.assertEqual(parse_csv(f.read()), [FIELDS] + [ROWS[i] for i in ALL])

    def test_output_file_json_relative(self):
        rc, out, err = self.cli("export", "--format", "json", "--status", "open", "--output", "open.json")
        self.assertEqual(rc, 0, err)
        self.assertEqual(out.strip(), "")
        with open(os.path.join(self.dir, "open.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f), [OBJS[i] for i in OPEN])

    def test_usage_errors_exit_2(self):
        for argv in (("export", "--format", "xml"), ("export",), ("export", "--format", "csv", "--status", "late")):
            rc, out, err = self.cli(*argv)
            self.assertEqual(rc, 2, argv)

    def test_empty_store(self):
        missing = os.path.join(self.dir, "none.json")
        rc, out, err = self.cli("export", "--format", "csv", store=missing)
        self.assertEqual(rc, 0, err)
        self.assertEqual(parse_csv(out), [FIELDS])
        rc, out, err = self.cli("export", "--format", "json", store=missing)
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out), [])

    def test_in_process_writes_to_out(self):
        from tasktrack.cli import main
        buf = io.StringIO()
        rc = main(["--store", self.store, "export", "--format", "json", "--status", "done"], out=buf)
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue()), [OBJS[i] for i in DONE])

    def test_listed_in_help(self):
        rc, out, err = self.cli("--help")
        self.assertEqual(rc, 0)
        self.assertIn("export", out)
