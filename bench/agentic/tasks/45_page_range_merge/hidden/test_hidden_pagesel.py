import io
import unittest
from contextlib import redirect_stdout

from pagesel import canonical, count, normalize, select
from pagesel.__main__ import main


class HiddenNormalize(unittest.TestCase):
    def test_adjacent(self):
        self.assertEqual(canonical("1-3,4-6"), "1-6")
        self.assertEqual(canonical("5,6,7"), "5-7")
        self.assertEqual(canonical("5,5,6"), "5-6")
        self.assertEqual(canonical("1-3,5-6"), "1-3,5-6")

    def test_contained(self):
        self.assertEqual(canonical("1-10,2-3"), "1-10")
        self.assertEqual(canonical("2-3,1-10"), "1-10")
        self.assertEqual(canonical("1-10,2-3,11"), "1-11")
        self.assertEqual(canonical("1-10,10-12,4-5"), "1-12")

    def test_unsorted(self):
        self.assertEqual(canonical("8-9,1-2"), "1-2,8-9")
        self.assertEqual(canonical("20, 4-6,1-3 ,9"), "1-6,9,20")
        self.assertEqual(normalize([(7, 9), (3, 4), (1, 1)]), [(1, 1), (3, 4), (7, 9)])

    def test_shared_endpoint(self):
        self.assertEqual(canonical("1-3,3-5"), "1-5")
        self.assertEqual(normalize([(3, 5), (1, 3)]), [(1, 5)])

    def test_normalize_list(self):
        self.assertEqual(normalize([(4, 6), (1, 3)]), [(1, 6)])
        self.assertEqual(normalize([(1, 10), (2, 3)]), [(1, 10)])

    def test_empty(self):
        self.assertEqual(normalize([]), [])


class HiddenSelect(unittest.TestCase):
    def test_clip_at_total(self):
        self.assertEqual(select("5-8", 6), [5, 6])
        self.assertEqual(select("1-3", 3), [1, 2, 3])
        self.assertEqual(select("2", 2), [2])
        self.assertEqual(count("5-8", 6), 2)

    def test_full_ranges(self):
        self.assertEqual(select("8-9, 1-3,4", 20), [1, 2, 3, 4, 8, 9])
        self.assertEqual(select("1-10,2-3", 12), list(range(1, 11)))
        self.assertEqual(count("4-6,1-3,3", 100), 6)

    def test_beyond_total(self):
        self.assertEqual(select("7-9", 6), [])
        self.assertEqual(select("1,7-9,3", 6), [1, 3])
        self.assertEqual(count("1,7-9,3", 6), 2)


class HiddenCli(unittest.TestCase):
    def run_cli(self, *argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(list(argv))
        return rc, buf.getvalue()

    def test_cli(self):
        self.assertEqual(self.run_cli("1-3,4-6"), (0, "1-6\n"))
        self.assertEqual(self.run_cli("5-8", "--total", "6"), (0, "5-8\npages: 5 6\n"))
        self.assertEqual(self.run_cli("8-9, 1-3,4", "--total", "8"), (0, "1-4,8-9\npages: 1 2 3 4 8\n"))


if __name__ == "__main__":
    unittest.main()
