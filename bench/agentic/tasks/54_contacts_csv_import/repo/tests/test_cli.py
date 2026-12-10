import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from contacts.cli import main


class CliTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "c.json")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(["--file", self.path] + list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_add_list(self):
        self.assertEqual(self.run_cli("add", "Ann Lee", "ann@example.com", "--phone", "555")[0], 0)
        self.assertEqual(self.run_cli("add", "Bob", "bob@example.com")[0], 0)
        self.assertEqual(self.run_cli("list"), (0, "Ann Lee <ann@example.com> 555\nBob <bob@example.com>\n", ""))

    def test_add_duplicate(self):
        self.run_cli("add", "Ann", "ann@example.com")
        rc, out, err = self.run_cli("add", "Ann 2", "ANN@example.com")
        self.assertEqual(rc, 1)
        self.assertEqual(err, "error: contact with email ANN@example.com already exists\n")


if __name__ == "__main__":
    unittest.main()
