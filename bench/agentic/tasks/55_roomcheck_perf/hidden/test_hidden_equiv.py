"""The optimized roomcheck must behave exactly like the original (kept in roomcheck_orig) on any input."""
import io
import os
import random
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta

import roomcheck
import roomcheck.cli
import roomcheck_orig
import roomcheck_orig.cli


def random_csv(rng, n, rooms, dup_at=None):
    names = ["R%d" % i for i in range(rooms)]
    base = datetime(2024, 5, 6, 8, 0)
    ids = rng.sample(range(10000), n)
    lines = ["id,room,start,end"]
    for i in range(n):
        start = base + timedelta(minutes=15 * rng.randint(0, 120))
        length = timedelta(minutes=15 * rng.randint(1, 12))
        bid = "x%d" % ids[i]
        if dup_at is not None and i == dup_at:
            bid = "x%d" % ids[rng.randint(0, i - 1)]
        lines.append("%s,%s,%s,%s" % (bid, rng.choice(names), start.strftime("%Y-%m-%dT%H:%M"),
                                      (start + length).strftime("%Y-%m-%dT%H:%M")))
        if rng.random() < 0.05:
            lines.append("")
    return "\n".join(lines) + "\n"


class Equivalence(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir)

    def write(self, text):
        p = os.path.join(self.dir, "b.csv")
        with open(p, "w") as f:
            f.write(text)
        return p

    def run_cli(self, mod, path):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = mod.main([path])
        return rc, out.getvalue(), err.getvalue()

    def test_random_inputs(self):
        rng = random.Random(55)
        total = 0
        for case in range(60):
            n = rng.randint(0, 250)
            path = self.write(random_csv(rng, n, rng.randint(1, 4)))
            want_b = roomcheck_orig.load_bookings(path)
            got_b = roomcheck.load_bookings(path)
            self.assertEqual(list(got_b), list(want_b))
            want = roomcheck_orig.find_conflicts(want_b)
            got = roomcheck.find_conflicts(got_b)
            self.assertEqual([tuple(c) for c in got], [tuple(c) for c in want], "case %d" % case)
            self.assertEqual(roomcheck.format_report(got_b, got), roomcheck_orig.format_report(want_b, want))
            self.assertEqual(self.run_cli(roomcheck.cli, path), self.run_cli(roomcheck_orig.cli, path))
            total += len(want)
        self.assertGreater(total, 1000)

    def test_unsorted_input_and_ties(self):
        text = ("id,room,start,end\n"
                "k,A,2024-01-01T12:00,2024-01-01T13:00\n"
                "c,A,2024-01-01T09:00,2024-01-01T12:00\n"
                "b,A,2024-01-01T09:00,2024-01-01T10:00\n"
                "a,A,2024-01-01T11:00,2024-01-01T11:30\n"
                "z,A,2024-01-01T09:00,2024-01-01T12:30\n"
                "m,B,2024-01-01T09:00,2024-01-02T09:00\n"
                "n,B,2024-01-01T23:00,2024-01-02T00:00\n")
        path = self.write(text)
        self.assertEqual(self.run_cli(roomcheck.cli, path), self.run_cli(roomcheck_orig.cli, path))
        got = [(c.first.id, c.second.id) for c in roomcheck.find_conflicts(roomcheck.load_bookings(path))]
        self.assertEqual(got, [("b", "c"), ("b", "z"), ("c", "z"), ("c", "a"), ("z", "a"), ("z", "k"), ("m", "n")])

    def test_errors_unchanged(self):
        rng = random.Random(7)
        for case in range(10):
            n = rng.randint(5, 200)
            path = self.write(random_csv(rng, n, 3, dup_at=rng.randint(1, n - 1)))
            want = self.run_cli(roomcheck_orig.cli, path)
            self.assertEqual(want[0], 1)
            self.assertEqual(self.run_cli(roomcheck.cli, path), want)
        for text in ["id,room,start\n", "id,room,start,end\na,A,2024-01-01T10:00,2024-01-01T09:00\n",
                     "id,room,start,end\na,A,2024-01-01T10:00,2024-01-01T11:00\na,A,2024-01-01T12:00\n",
                     "id,room,start,end\na,A,2024-01-01T10:00,2024-01-01T11:00\nb,A,2024-13-01T10:00,x\n"]:
            path = self.write(text)
            self.assertEqual(self.run_cli(roomcheck.cli, path), self.run_cli(roomcheck_orig.cli, path), text)


if __name__ == "__main__":
    unittest.main()
