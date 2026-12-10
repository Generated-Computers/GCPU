import unittest

from recq import MISSING, get_field
from recq.sorting import sort_records


class FieldTests(unittest.TestCase):
    def test_get_field(self):
        r = {"a": {"b": 1, "c": None}, "s": "x"}
        self.assertEqual(get_field(r, "a.b"), 1)
        self.assertIsNone(get_field(r, "a.c"))
        self.assertIs(get_field(r, "a.d"), MISSING)
        self.assertIs(get_field(r, "s.x"), MISSING)

    def test_sort_missing_last(self):
        recs = [{"id": 1}, {"id": 2, "n": 5}, {"id": 3, "n": 1}]
        self.assertEqual([r["id"] for r in sort_records(recs, "n")], [3, 2, 1])
        self.assertEqual([r["id"] for r in sort_records(recs, "n", desc=True)], [2, 3, 1])


if __name__ == "__main__":
    unittest.main()
