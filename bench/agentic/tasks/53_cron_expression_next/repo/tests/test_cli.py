import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from cronlite.cli import main


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(list(argv))
    return rc, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_next(self):
        self.assertEqual(run("next", "30 9 * * *", "--after", "2025-01-06 10:00", "-n", "2"),
                         (0, "2025-01-07 09:30 Tue\n2025-01-08 09:30 Wed\n", ""))

    def test_error(self):
        self.assertEqual(run("next", "61 * * * *", "--after", "2025-01-06 10:00"),
                         (2, "", "error: invalid minute field: '61'\n"))


if __name__ == "__main__":
    unittest.main()
