import contextlib
import io
import os
import tempfile
import unittest

from todo import Store
from todo.cli import main

TASKS = [
    ("Buy milk", 2, "2024-05-03", ["home", "errand"]),
    ("write report", 1, "2024-05-01", ["work"]),
    ("Call mom", 3, None, ["home"]),
    ("Fix bike", 1, "2024-05-03", ["home", "errand"]),
    ("answer email", 2, None, ["work", "errand"]),
    ("Book flights", 1, "2024-04-28", []),
]


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class HiddenQuery(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "todo.json")
        s = Store(self.path)
        for title, prio, due, tags in TASKS:
            s.add(title, prio, due, tags)
        s.complete(4)
        self.s = Store(self.path)

    def tearDown(self):
        self._tmp.cleanup()

    def ids(self, **kw):
        return [t.id for t in self.s.query(**kw)]

    def test_default(self):
        self.assertEqual(self.ids(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(self.s.query()[0].title, "Buy milk")

    def test_status(self):
        self.assertEqual(self.ids(status="open"), [1, 2, 3, 5, 6])
        self.assertEqual(self.ids(status="done"), [4])
        self.assertEqual(self.ids(status="all"), [1, 2, 3, 4, 5, 6])

    def test_tags(self):
        self.assertEqual(self.ids(tags=["home"]), [1, 3, 4])
        self.assertEqual(self.ids(tags=("home", "errand")), [1, 4])
        self.assertEqual(self.ids(tags=["errand"], status="open"), [1, 5])
        self.assertEqual(self.ids(tags=["nope"]), [])

    def test_sort_priority(self):
        self.assertEqual(self.ids(sort="priority"), [2, 4, 6, 1, 5, 3])
        self.assertEqual(self.ids(sort="priority", reverse=True), [3, 5, 1, 6, 4, 2])

    def test_sort_due(self):
        self.assertEqual(self.ids(sort="due"), [6, 2, 1, 4, 3, 5])
        self.assertEqual(self.ids(sort="due", reverse=True), [4, 1, 2, 6, 5, 3])
        self.assertEqual(self.ids(sort="due", status="open", tags=["errand"]), [1, 5])

    def test_sort_title(self):
        self.assertEqual(self.ids(sort="title"), [5, 6, 1, 3, 4, 2])
        self.assertEqual(self.ids(sort="title", reverse=True), [2, 4, 3, 1, 6, 5])

    def test_sort_id_reverse(self):
        self.assertEqual(self.ids(reverse=True), [6, 5, 4, 3, 2, 1])

    def test_errors(self):
        with self.assertRaises(ValueError) as cm:
            self.s.query(status="pending")
        self.assertEqual(str(cm.exception), "unknown status: pending")
        with self.assertRaises(ValueError) as cm:
            self.s.query(sort="date")
        self.assertEqual(str(cm.exception), "unknown sort key: date")

    def test_cli_filter_sort(self):
        f = ["--file", self.path]
        code, out, _ = run(f + ["list", "--open", "--tag", "home", "--sort", "priority"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "[ ] 1 (p2) Buy milk due:2024-05-03 #home #errand\n[ ] 3 (p3) Call mom #home\n")
        code, out, _ = run(f + ["list", "--done"])
        self.assertEqual(out, "[x] 4 (p1) Fix bike due:2024-05-03 #home #errand\n")
        code, out, _ = run(f + ["list", "--sort", "due", "--reverse", "--tag", "errand"])
        self.assertEqual([line[4:].split()[0] for line in out.splitlines()], ["4", "1", "5"])
        code, out, _ = run(f + ["list", "--tag", "work", "--tag", "home"])
        self.assertEqual((code, out), (0, "(no tasks)\n"))
        code, out, _ = run(f + ["list", "--sort", "title"])
        self.assertEqual([line[4:].split()[0] for line in out.splitlines()], ["5", "6", "1", "3", "4", "2"])
        code, out, _ = run(f + ["list"])
        self.assertEqual([line[4:].split()[0] for line in out.splitlines()], ["1", "2", "3", "4", "5", "6"])


if __name__ == "__main__":
    unittest.main()
