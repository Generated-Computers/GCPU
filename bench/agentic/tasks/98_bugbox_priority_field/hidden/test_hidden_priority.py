"""hidden behaviour tests for the priority field, through the real CLI on a database with old records"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
MSG = "error: invalid priority '%s' (expected one of: low, normal, high, urgent)"


class PriorityCli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.db = os.path.join(self.dir, "issues.jsonl")
        shutil.copy(os.path.join(HERE, "legacy.jsonl"), self.db)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def cli(self, *argv):
        r = subprocess.run([sys.executable, "-m", "bugbox", "--db", self.db] + list(argv), cwd="/workspace",
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        return r.returncode, r.stdout, r.stderr

    def ok(self, *argv):
        rc, out, err = self.cli(*argv)
        self.assertEqual(rc, 0, "%s -> rc %d: %s" % (argv, rc, err))
        return out

    def ids(self, *argv):
        return [int(line.split()[0]) for line in self.ok("list", *argv).splitlines()[2:]]

    def records(self):
        with open(self.db) as fh:
            return {r["id"]: r for r in (json.loads(l) for l in fh if l.strip())}

    def test_table(self):
        self.assertEqual(self.ok("list", "--status", "all"), (
            "ID  STATUS  PRIORITY  ASSIGNEE  LABELS     TITLE\n"
            "--  ------  --------  --------  ---------  -----------------------\n"
            "1   open    normal    ann       bug        Crash on startup\n"
            "2   open    high      bob       perf       Slow search\n"
            "3   closed  low       -         ui         Typo in footer\n"
            "4   open    urgent    ann       bug, data  Data loss on save\n"
            "5   open    normal    -         -          Export to CSV\n"
            "6   open    low       cid       ui         Login button misaligned\n"
            "7   closed  urgent    -         -          Security audit\n"
            "8   open    high      bob       ci         Flaky test\n"
            "9   open    normal    dee       docs       Update docs\n"))

    def test_sort_priority(self):
        self.assertEqual(self.ids("--status", "all", "--sort", "priority"), [4, 7, 2, 8, 1, 5, 9, 3, 6])
        self.assertEqual(self.ids("--sort", "priority"), [4, 2, 8, 1, 5, 9, 6])
        self.assertEqual(self.ids("--sort", "priority", "--assignee", "ann"), [4, 1])
        self.assertEqual(self.ids("--sort", "title", "--status", "all"), [1, 4, 5, 8, 6, 7, 2, 3, 9])
        self.assertEqual(self.ids(), [1, 2, 4, 5, 6, 8, 9])
        out = self.ok("list", "--status", "all", "--sort", "priority", "--json")
        self.assertEqual([json.loads(l)["id"] for l in out.splitlines()], [4, 7, 2, 8, 1, 5, 9, 3, 6])

    def test_filter(self):
        self.assertEqual(self.ids("--priority", "high"), [2, 8])
        self.assertEqual(self.ids("--priority", "urgent", "--status", "all"), [4, 7])
        self.assertEqual(self.ids("--priority", "urgent", "--status", "closed"), [7])
        self.assertEqual(self.ids("--priority", "normal"), [1, 5, 9])
        self.assertEqual(self.ids("--priority", "normal", "--assignee", "ann"), [1])
        self.assertEqual(self.ids("--priority", "low", "--status", "all", "--sort", "title"), [6, 3])
        self.assertEqual(self.ok("list", "--priority", "low", "--status", "closed", "--label", "bug"), "no issues\n")

    def test_json_has_priority(self):
        out = self.ok("list", "--status", "all", "--json")
        got = {json.loads(l)["id"]: json.loads(l)["priority"] for l in out.splitlines()}
        self.assertEqual(got, {1: "normal", 2: "high", 3: "low", 4: "urgent", 5: "normal", 6: "low",
                               7: "urgent", 8: "high", 9: "normal"})

    def test_show(self):
        self.assertEqual(self.ok("show", "5"), "#5 Export to CSV\nStatus: open\nPriority: normal\nAssignee: -\nLabels: -\n")
        self.assertEqual(self.ok("show", "4"),
                         "#4 Data loss on save\nStatus: open\nPriority: urgent\nAssignee: ann\nLabels: bug, data\n")

    def test_create(self):
        self.assertEqual(self.ok("create", "Memory leak", "--priority", "high", "--label", "bug"), "created #10\n")
        self.assertEqual(self.ok("create", "Nice to have"), "created #11\n")
        self.assertEqual(self.ok("create", "Tiny", "--priority", "low", "--assignee", "dee"), "created #12\n")
        recs = self.records()
        self.assertEqual([recs[i].get("priority") for i in (10, 11, 12)], ["high", "normal", "low"])
        self.assertEqual(recs[10]["labels"], ["bug"])
        self.assertIn("Priority: high", self.ok("show", "10").splitlines())
        self.assertIn("Priority: normal", self.ok("show", "11").splitlines())
        self.assertEqual(self.ids("--sort", "priority"), [4, 2, 8, 10, 1, 5, 9, 11, 6, 12])

    def test_edit(self):
        self.assertEqual(self.ok("edit", "1", "--priority", "urgent"), "updated #1\n")
        self.assertEqual(self.ok("show", "1"),
                         "#1 Crash on startup\nStatus: open\nPriority: urgent\nAssignee: ann\nLabels: bug\n")
        self.assertEqual(self.records()[1]["priority"], "urgent")
        self.ok("edit", "2", "--title", "Slow search on big databases")
        self.ok("edit", "4", "--add-label", "p0", "--unassign")
        self.ok("close", "8")
        self.ok("edit", "5", "--priority", "low")
        self.ok("edit", "6", "--priority", "normal")
        self.assertEqual(self.ok("show", "2").splitlines()[:3],
                         ["#2 Slow search on big databases", "Status: open", "Priority: high"])
        self.assertIn("Priority: urgent", self.ok("show", "4").splitlines())
        self.assertIn("Priority: high", self.ok("show", "8").splitlines())
        self.assertEqual(self.ids("--status", "all", "--sort", "priority"), [1, 4, 7, 2, 8, 6, 9, 3, 5])
        rec = self.records()
        self.assertEqual((rec[4]["labels"], rec[4]["assignee"], rec[4]["title"]), (["bug", "data", "p0"], None,
                                                                                     "Data loss on save"))

    def test_invalid(self):
        with open(self.db) as fh:
            before = fh.read()
        for argv, bad in ((["create", "x", "--priority", "asap"], "asap"),
                          (["edit", "1", "--priority", "URGENT"], "URGENT"),
                          (["edit", "5", "--priority", "medium", "--title", "renamed"], "medium"),
                          (["list", "--priority", "none"], "none"),
                          (["list", "--status", "all", "--sort", "priority", "--priority", "High"], "High")):
            rc, out, err = self.cli(*argv)
            self.assertEqual(rc, 2, argv)
            self.assertIn(MSG % bad, err.splitlines(), argv)
        with open(self.db) as fh:
            self.assertEqual(fh.read(), before, "the database changed after invalid input")


if __name__ == "__main__":
    unittest.main()
