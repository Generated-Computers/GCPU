import json
import unittest

from helpers import CliCase


class CliTests(CliCase):
    def test_list(self):
        rc, out, err = self.run_cli("list")
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines()[0], "   1  Python docs <https://docs.python.org/3/>  [docs, python]")
        self.assertEqual(len(out.splitlines()), 3)

    def test_list_tag_normalized(self):
        rc, out, err = self.run_cli("list", "--tag", "PYTHON")
        self.assertEqual((rc, len(out.splitlines())), (0, 1))

    def test_add_and_tag(self):
        self.assertEqual(self.run_cli("add", "https://x.org", "--title", "X", "--tag", "News")[:2], (0, "added 5\n"))
        self.assertEqual(self.run_cli("tag", "5", "misc")[0], 0)
        with open(self.db) as f:
            data = json.load(f)
        self.assertEqual(data["bookmarks"][-1]["tags"], ["misc", "news"])
        self.assertEqual(data["next_id"], 6)

    def test_errors(self):
        self.assertEqual(self.run_cli("rm", "3"), (1, "", "error: no bookmark with id 3\n"))
        rc, out, err = self.run_cli("tag", "1", "bad tag")
        self.assertEqual((rc, err), (1, "error: invalid tag 'bad tag'\n"))


if __name__ == "__main__":
    unittest.main()
