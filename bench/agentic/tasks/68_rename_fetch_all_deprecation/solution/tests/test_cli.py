import io
import json
import os
import unittest

from pagerkit.cli import main

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "demo.json")


class CliTest(unittest.TestCase):
    def run_cli(self, *argv):
        out = io.StringIO()
        rc = main(["--data", DATA] + list(argv), out=out)
        return rc, out.getvalue()

    def test_list(self):
        rc, out = self.run_cli("list", "users", "--batch-size", "4", "--filter", "team=core")
        self.assertEqual(rc, 0)
        self.assertEqual([json.loads(line)["name"] for line in out.splitlines()], ["cyd", "fay", "ivy"])

    def test_export(self):
        rc, out = self.run_cli("export", "orders", "--fields", "id,status", "--batch-size", "3")
        self.assertEqual(rc, 0)
        self.assertEqual(out.splitlines()[:3], ["id,status", "100,open", "101,paid"])

    def test_top(self):
        rc, out = self.run_cli("top", "orders", "status", "-n", "2")
        self.assertEqual((rc, out), (0, "open\t6\npaid\t4\n"))

    def test_bad_batch_size(self):
        rc, _ = self.run_cli("list", "users", "--batch-size", "500")
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
