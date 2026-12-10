import unittest

from statkit import mean, median, mode


class TestCore(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)

    def test_median_sorted(self):
        self.assertEqual(median([1, 2, 3]), 2)
        self.assertEqual(median([1, 2, 3, 4]), 2.5)

    def test_mode(self):
        self.assertEqual(mode([3, 1, 3, 2]), 3)


if __name__ == "__main__":
    unittest.main()
