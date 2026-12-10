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


if __name__ == "__main__":
    unittest.main()
