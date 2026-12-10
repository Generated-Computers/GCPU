import contextlib
import io

from helpers import StoreCase


class DoneTests(StoreCase):
    def test_marks_done(self):
        rc, out = self.run_cli("done", "2")
        self.assertEqual(rc, 0)
        self.assertEqual(out, "done: 2 Update dependencies\n")
        status = {t["id"]: t["status"] for t in self.stored()["tasks"]}
        self.assertEqual(status[2], "done")

    def test_unknown_id_reports_and_continues(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc, out = self.run_cli("done", "99", "4")
        self.assertEqual(rc, 1)
        self.assertIn("no task 99", err.getvalue())
        status = {t["id"]: t["status"] for t in self.stored()["tasks"]}
        self.assertEqual(status[4], "done")
