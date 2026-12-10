import os
import unittest

from textdiff import PatchError, diffstat, parse_hunk_header

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


class StatTests(unittest.TestCase):
    def test_header(self):
        self.assertEqual(parse_hunk_header("@@ -3,4 +3,5 @@\n"), (3, 4, 3, 5))
        self.assertEqual(parse_hunk_header("@@ -7 +7,2 @@ def f():"), (7, 1, 7, 2))
        self.assertEqual(parse_hunk_header("@@ -0,0 +1 @@"), (0, 0, 1, 1))
        with self.assertRaises(PatchError):
            parse_hunk_header("@@ -a +1 @@")

    def test_stat(self):
        with open(os.path.join(EX, "greeting.patch"), encoding="utf-8") as f:
            self.assertEqual(diffstat(f.read()), (2, 3, 2))


if __name__ == "__main__":
    unittest.main()
