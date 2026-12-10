import unittest

from pkgres import VersionError, parse_version, sort_versions


class VersionTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_version("1.10.3"), (1, 10, 3))
        self.assertEqual(parse_version("1.2.0"), parse_version("1.2"))
        self.assertEqual(parse_version("0"), (0,))

    def test_bad(self):
        for bad in ["", "1.", "a", "1.x", "-1", "1..2"]:
            with self.assertRaises(VersionError):
                parse_version(bad)

    def test_sort(self):
        self.assertEqual(sort_versions(["1.10", "1.2", "1.9.9", "0.1"]), ["0.1", "1.2", "1.9.9", "1.10"])
        self.assertEqual(sort_versions(["1.10", "1.2"], reverse=True), ["1.10", "1.2"])


if __name__ == "__main__":
    unittest.main()
