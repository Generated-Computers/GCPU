import csv
import io
import json
import os

from helpers import StoreCase


class ExportTests(StoreCase):
    def test_csv_all_sorted_by_id(self):
        rc, out = self.run_cli("export", "--format", "csv")
        self.assertEqual(rc, 0)
        rows = list(csv.reader(io.StringIO(out)))
        self.assertEqual(rows[0], ["id", "title", "status", "due", "tags"])
        self.assertEqual(rows[1], ["1", "Fix login bug", "done", "", "bug;auth"])
        self.assertEqual(rows[4], ["4", "Plan Q2, budget", "open", "2024-02-01", ""])
        self.assertEqual(len(rows), 5)

    def test_json_open_only(self):
        rc, out = self.run_cli("export", "--format", "json", "--status", "open")
        data = json.loads(out)
        self.assertEqual([t["id"] for t in data], [2, 3, 4])
        self.assertEqual(data[0], {"id": 2, "title": "Update dependencies", "status": "open", "due": None,
                                   "tags": ["chore"]})

    def test_status_done(self):
        rc, out = self.run_cli("export", "--format", "json", "--status", "done")
        self.assertEqual([t["id"] for t in json.loads(out)], [1])

    def test_output_file(self):
        target = os.path.join(self.dir, "out.csv")
        rc, out = self.run_cli("export", "--format", "csv", "--output", target)
        self.assertEqual((rc, out), (0, ""))
        with open(target, newline="") as f:
            self.assertEqual(len(list(csv.reader(f))), 5)

    def test_bad_format(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_cli("export", "--format", "xml")
        self.assertEqual(cm.exception.code, 2)
