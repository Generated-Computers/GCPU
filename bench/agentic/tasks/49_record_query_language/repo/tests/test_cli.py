import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout

from recq.cli import main

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "users.jsonl")


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = main([DATA] + list(argv))
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


def ids(out):
    return [json.loads(l)["id"] for l in out.splitlines()]


class CliTests(unittest.TestCase):
    def test_all(self):
        rc, out, err = run()
        self.assertEqual(ids(out), list(range(1, 11)))

    def test_eq(self):
        self.assertEqual(ids(run("--eq", "role=admin")[1]), [1, 3])
        self.assertEqual(ids(run("--eq", "role=dev", "--eq", "address.city=Wilmslow")[1]), [2])

    def test_sort_limit(self):
        rc, out, err = run("--sort", "age", "--limit", "3", "--fields", "id,age")
        self.assertEqual(out, '{"id": 4, "age": 28.5}\n{"id": 1, "age": 36}\n{"id": 2, "age": 41}\n')

    def test_table(self):
        rc, out, err = run("--eq", "role=lead", "--fields", "id,name,address.zip", "--format", "table")
        self.assertEqual(out, "id  name               address.zip\n"
                              "5   Margaret Hamilton  2134\n"
                              "7   Barbara Liskov\n")

    def test_bad_eq(self):
        self.assertEqual(run("--eq", "role"), (2, "", "error: --eq expects FIELD=VALUE, got 'role'\n"))


if __name__ == "__main__":
    unittest.main()
