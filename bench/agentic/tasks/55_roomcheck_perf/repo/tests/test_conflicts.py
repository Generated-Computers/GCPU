import os
import unittest

from roomcheck import find_conflicts, format_report, load_bookings

SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "sample.csv")

REPORT = """11 bookings in 4 rooms, 5 conflicts
room Atlas: 2 conflicts
  r2 2024-03-04 10:00-11:00 overlaps r3 2024-03-04 10:30-12:00
  r3 2024-03-04 10:30-12:00 overlaps r9 2024-03-04 11:30-11:45
room Borealis: 2 conflicts
  r4 2024-03-04 09:00-17:00 overlaps r5 2024-03-04 09:00-09:30
  r4 2024-03-04 09:00-17:00 overlaps r6 2024-03-04 13:00-14:00
room Cosmos: 1 conflicts
  r7 2024-03-04 23:00-2024-03-05 01:00 overlaps r8 2024-03-05 00:30-02:00
"""


class ConflictTests(unittest.TestCase):
    def test_pairs(self):
        got = [(c.room, c.first.id, c.second.id) for c in find_conflicts(load_bookings(SAMPLE))]
        self.assertEqual(got, [("Atlas", "r2", "r3"), ("Atlas", "r3", "r9"), ("Borealis", "r4", "r5"),
                               ("Borealis", "r4", "r6"), ("Cosmos", "r7", "r8")])

    def test_report(self):
        bs = load_bookings(SAMPLE)
        self.assertEqual(format_report(bs, find_conflicts(bs)), REPORT)

    def test_no_conflicts(self):
        bs = [b for b in load_bookings(SAMPLE) if b.id in ("r1", "r2", "r10")]
        self.assertEqual(find_conflicts(bs), [])
        self.assertEqual(format_report(bs, []), "3 bookings in 1 rooms, 0 conflicts\n")


if __name__ == "__main__":
    unittest.main()
