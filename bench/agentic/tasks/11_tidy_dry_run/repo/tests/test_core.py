import os
import tempfile
import unittest

from helpers import SAMPLE, make_tree
from tidy import find_junk, remove_paths


class TestCore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        make_tree(self.root, SAMPLE)

    def tearDown(self):
        self._tmp.cleanup()

    def test_find_defaults(self):
        self.assertEqual(find_junk(self.root),
                         ["build", "main.pyc", "notes.txt~", "pkg/__pycache__", "pkg/util.pyc", "src/fast.o"])

    def test_find_custom(self):
        self.assertEqual(find_junk(self.root, patterns=["*.c"], dirs=["docs"]), ["docs", "src/fast.c"])

    def test_remove(self):
        n = remove_paths(self.root, find_junk(self.root))
        self.assertEqual(n, 6)
        self.assertFalse(os.path.exists(os.path.join(self.root, "build")))
        self.assertFalse(os.path.exists(os.path.join(self.root, "pkg", "util.pyc")))
        self.assertTrue(os.path.exists(os.path.join(self.root, "pkg", "util.py")))
        self.assertEqual(find_junk(self.root), [])


if __name__ == "__main__":
    unittest.main()
