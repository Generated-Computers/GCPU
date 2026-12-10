import unittest

import fastats


class VersionTest(unittest.TestCase):
    def test_version(self):
        self.assertEqual(fastats.version(), "0.3.0")


class MeanTest(unittest.TestCase):
    def test_mean_of_list(self):
        self.assertAlmostEqual(fastats.mean([1, 2, 3, 4]), 2.5)

    def test_mean_of_floats(self):
        self.assertAlmostEqual(fastats.mean([0.5, 0.25, 0.75]), 0.5)

    def test_mean_of_empty(self):
        with self.assertRaises(ValueError):
            fastats.mean([])


class QuantileTest(unittest.TestCase):
    def test_median(self):
        self.assertAlmostEqual(fastats.quantile([3, 1, 2, 4], 0.5), 2.5)

    def test_bad_q(self):
        with self.assertRaises(ValueError):
            fastats.quantile([1, 2], 1.5)


class HistogramTest(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(fastats.histogram([0, 1, 2, 9, 10, 11], 0, 10, 5), [2, 1, 0, 0, 2])


if __name__ == "__main__":
    unittest.main()
