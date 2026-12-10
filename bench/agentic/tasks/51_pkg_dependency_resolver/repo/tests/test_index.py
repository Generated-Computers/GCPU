import os
import unittest

from pkgres import Index, IndexFormatError, UnknownPackage, load_index

HERE = os.path.dirname(os.path.abspath(__file__))


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.idx = load_index(os.path.join(HERE, "..", "data", "index.json"))

    def test_versions_highest_first(self):
        self.assertEqual(self.idx.versions("http"), ["2.1.0", "2.0.0", "1.6.2", "1.5.0"])

    def test_requires(self):
        self.assertEqual([r.text for r in self.idx.requires("web", "2.4.1")], ["http>=1.5,<3", "tmpl>=1.2,<2", "log"])

    def test_unknown(self):
        with self.assertRaises(UnknownPackage):
            self.idx.versions("nope")
        self.assertNotIn("term", self.idx)

    def test_bad_index(self):
        with self.assertRaises(IndexFormatError):
            Index({"a": {"1.x": []}})
        with self.assertRaises(IndexFormatError):
            Index({"a": {"1.0": ["B>1"]}})


if __name__ == "__main__":
    unittest.main()
