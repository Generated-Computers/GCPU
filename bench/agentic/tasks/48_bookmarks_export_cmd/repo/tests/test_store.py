import os
import tempfile
import unittest

from bmlib import Store, normalize_tag


class StoreTests(unittest.TestCase):
    def test_roundtrip(self):
        p = os.path.join(tempfile.mkdtemp(), "b.json")
        s = Store(p)
        s.add("https://a", "A", ["x"], added="2024-01-01")
        s.add("https://b", "B", ["Y", "x"], added="2024-01-02")
        s.remove(1)
        s.save()
        s2 = Store(p)
        self.assertEqual([b.id for b in s2.all()], [2])
        self.assertEqual(s2.get(2).tags, ["x", "y"])
        self.assertEqual(s2.add("https://c").id, 3)

    def test_normalize_tag(self):
        self.assertEqual(normalize_tag(" Py-3 "), "py-3")
        with self.assertRaises(ValueError):
            normalize_tag("a b")


if __name__ == "__main__":
    unittest.main()
