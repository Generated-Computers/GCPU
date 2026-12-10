import json
import unittest

from helpers import CliCase


class ListTest(CliCase):
    def test_default_lists_open(self):
        rc, out, err = self.run_cli("list")
        self.assertEqual(rc, 0, err)
        self.assertEqual(out, (
            "ID  STATUS  PRIORITY  ASSIGNEE  LABELS  TITLE\n"
            "--  ------  --------  --------  ------  -----------\n"
            "1   open    normal    ann       bug     Login fails\n"
            "3   open    normal    bob       -       Add docs\n"))

    def test_all_sorted_by_title(self):
        rc, out, err = self.run_cli("list", "--status", "all", "--sort", "title")
        self.assertEqual([line.split()[0] for line in out.splitlines()[2:]], ["3", "2", "1"])

    def test_filters(self):
        rc, out, err = self.run_cli("list", "--status", "all", "--label", "ui")
        self.assertEqual([line.split()[0] for line in out.splitlines()[2:]], ["2"])
        rc, out, err = self.run_cli("list", "--assignee", "bob")
        self.assertEqual([line.split()[0] for line in out.splitlines()[2:]], ["3"])

    def test_json(self):
        rc, out, err = self.run_cli("list", "--status", "closed", "--json")
        rec = json.loads(out)
        self.assertEqual(rec["id"], 2)
        self.assertEqual(rec["labels"], ["feature", "ui"])

    def test_bad_status(self):
        rc, out, err = self.run_cli("list", "--status", "done")
        self.assertEqual(rc, 2)
        self.assertEqual(err, "error: invalid status 'done' (expected one of: open, closed, all)\n")

    def test_empty(self):
        rc, out, err = self.run_cli("list", "--label", "nope")
        self.assertEqual(out, "no issues\n")


class CreateShowEditTest(CliCase):
    def test_create_and_show(self):
        rc, out, err = self.run_cli("create", "  New   thing ", "--label", "bug", "--label", "bug")
        self.assertEqual((rc, out), (0, "created #4\n"))
        rc, out, err = self.run_cli("show", "4")
        self.assertEqual(out, "#4 New thing\nStatus: open\nPriority: normal\nAssignee: -\nLabels: bug\n")

    def test_create_invalid_label_writes_nothing(self):
        before = self.db_text()
        rc, out, err = self.run_cli("create", "x", "--label", "Bad Label")
        self.assertEqual(rc, 2)
        self.assertTrue(err.startswith("error: invalid label"))
        self.assertEqual(self.db_text(), before)

    def test_edit_changes_only_given_fields(self):
        rc, out, err = self.run_cli("edit", "1", "--add-label", "urgent-fix", "--unassign")
        self.assertEqual((rc, out), (0, "updated #1\n"))
        rc, out, err = self.run_cli("show", "1")
        self.assertEqual(out, "#1 Login fails\nStatus: open\nPriority: normal\nAssignee: -\nLabels: bug, urgent-fix\n")

    def test_close_reopen(self):
        self.run_cli("close", "3")
        rc, out, err = self.run_cli("list")
        self.assertEqual([line.split()[0] for line in out.splitlines()[2:]], ["1"])
        self.run_cli("reopen", "3")
        rc, out, err = self.run_cli("show", "3")
        self.assertIn("Status: open", out)

    def test_not_found(self):
        rc, out, err = self.run_cli("show", "99")
        self.assertEqual((rc, err), (1, "error: issue #99 not found\n"))


class PriorityTest(CliCase):
    def ids(self, *argv):
        rc, out, err = self.run_cli("list", *argv)
        self.assertEqual(rc, 0, err)
        return [line.split()[0] for line in out.splitlines()[2:]]

    def test_create_edit_filter_sort(self):
        self.assertEqual(self.run_cli("create", "Outage", "--priority", "urgent")[0], 0)
        self.assertEqual(self.run_cli("edit", "3", "--priority", "low")[0], 0)
        self.assertEqual(self.run_cli("edit", "3", "--title", "Add more docs")[0], 0)
        self.assertIn("Priority: low", self.run_cli("show", "3")[1])
        self.assertEqual(self.ids("--priority", "urgent"), ["4"])
        self.assertEqual(self.ids("--status", "all", "--sort", "priority"), ["4", "1", "2", "3"])
        rec = json.loads(self.run_cli("list", "--json", "--priority", "low")[1])
        self.assertEqual((rec["id"], rec["priority"]), (3, "low"))

    def test_invalid_priority(self):
        before = self.db_text()
        msg = "error: invalid priority 'asap' (expected one of: low, normal, high, urgent)\n"
        for argv in (["create", "x", "--priority", "asap"], ["edit", "1", "--priority", "asap"],
                     ["list", "--priority", "asap"]):
            rc, out, err = self.run_cli(*argv)
            self.assertEqual((rc, err), (2, msg), argv)
        self.assertEqual(self.db_text(), before)


if __name__ == "__main__":
    unittest.main()
