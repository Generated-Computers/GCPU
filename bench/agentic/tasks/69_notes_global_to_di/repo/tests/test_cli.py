import contextlib
import io
import os
import tempfile
import unittest

from notes import cli, config, db


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        db.close()
        config.DB_PATH = os.path.join(self.tmp.name, "cli.db")

    def tearDown(self):
        db.close()
        self.tmp.cleanup()

    def test_add_list_show_rm(self):
        self.assertEqual(run("add", "Buy milk", "--tag", "home"), (0, "added note 1\n", ""))
        self.assertEqual(run("add", "Call Bob", "--body", "re: invoice"), (0, "added note 2\n", ""))
        self.assertEqual(run("list"), (0, "  1  Buy milk  [home]\n  2  Call Bob\n", ""))
        self.assertEqual(run("list", "--tag", "home")[1], "  1  Buy milk  [home]\n")
        self.assertEqual(run("show", "2"), (0, "# Call Bob\n\nre: invoice\n", ""))
        self.assertEqual(run("rm", "1"), (0, "deleted note 1\n", ""))
        self.assertEqual(run("show", "1"), (1, "", "note 1 not found\n"))

    def test_search_and_export(self):
        run("add", "Alpha", "--body", "needle here")
        run("add", "Beta")
        self.assertEqual(run("search", "NEEDLE")[1], "  1  Alpha\n")
        self.assertEqual(run("export")[1], "# Notes\n\n## Alpha\n\nneedle here\n\n## Beta\n")


if __name__ == "__main__":
    unittest.main()
