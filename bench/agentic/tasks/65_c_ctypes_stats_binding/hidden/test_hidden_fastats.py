import ctypes
import math
import os
import unittest

import fastats

LIB = os.path.join(os.path.dirname(os.path.abspath(fastats.__file__)), "libfstats.so")


def gen(values):
    for v in values:
        yield v


class Mean(unittest.TestCase):
    def test_values(self):
        self.assertEqual(fastats.mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(fastats.mean((0.5, 0.25)), 0.375)
        self.assertEqual(fastats.mean(range(1, 101)), 50.5)
        self.assertEqual(fastats.mean(gen([2, 4, 9])), 5.0)
        self.assertEqual(fastats.mean([-7.5]), -7.5)
        self.assertIsInstance(fastats.mean([1, 2]), float)

    def test_large(self):
        self.assertAlmostEqual(fastats.mean(range(100000)), 49999.5, places=6)
        self.assertAlmostEqual(fastats.mean(x * 0.5 for x in range(200001)), 50000.0, places=6)

    def test_empty(self):
        with self.assertRaises(ValueError):
            fastats.mean([])
        with self.assertRaises(ValueError):
            fastats.mean(gen([]))


class Quantile(unittest.TestCase):
    def test_values(self):
        data = [3, 1, 2, 4]
        self.assertEqual(fastats.quantile(data, 0.5), 2.5)
        self.assertEqual(fastats.quantile(data, 0), 1.0)
        self.assertEqual(fastats.quantile(data, 1), 4.0)
        self.assertEqual(fastats.quantile(data, 0.25), 1.75)
        self.assertEqual(fastats.quantile(data, 0.75), 3.25)
        self.assertEqual(data, [3, 1, 2, 4])
        self.assertEqual(fastats.quantile(gen([10, 0, 5]), 0.5), 5.0)
        self.assertEqual(fastats.quantile((7,), 0.9), 7.0)
        self.assertEqual(fastats.quantile(range(101), 0.9), 90.0)
        self.assertIsInstance(fastats.quantile([1, 2], 0.5), float)

    def test_large(self):
        self.assertEqual(fastats.quantile(range(100000, 0, -1), 0.5), 50000.5)

    def test_errors(self):
        for q in (-0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError, msg="q=%r" % q):
                fastats.quantile([1, 2, 3], q)
        with self.assertRaises(ValueError):
            fastats.quantile([], 0.5)
        with self.assertRaises(ValueError):
            fastats.quantile(gen([]), 0.0)


class Histogram(unittest.TestCase):
    def test_values(self):
        data = [0, 1, 2, 2.5, 9.99, 10, 10.5, -1, 5]
        h = fastats.histogram(data, 0, 10, 5)
        self.assertEqual(h, [2, 2, 1, 0, 2])
        self.assertTrue(all(type(c) is int for c in h), h)
        self.assertEqual(fastats.histogram(range(1000), 0, 1000, 10), [100] * 10)
        self.assertEqual(fastats.histogram(gen([0.5, 1.5, 1.75]), 0, 2, 2), [1, 2])
        self.assertEqual(fastats.histogram((-3, -2.5), -4, -2, 4), [0, 0, 1, 1])
        self.assertEqual(fastats.histogram([], 0, 1, 3), [0, 0, 0])
        self.assertEqual(fastats.histogram([1, 2, 3], 0, 4, 1), [3])
        self.assertEqual(fastats.histogram([float("nan"), 1], 0, 4, 2), [1, 0])

    def test_large(self):
        h = fastats.histogram((i % 7 for i in range(70000)), 0, 7, 7)
        self.assertEqual(h, [10000] * 7)

    def test_errors(self):
        with self.assertRaises(ValueError):
            fastats.histogram([1], 0, 1, 0)
        with self.assertRaises(ValueError):
            fastats.histogram([1], 1, 1, 3)
        with self.assertRaises(ValueError):
            fastats.histogram([1], 2, 1, 3)
        with self.assertRaises(ValueError):
            fastats.histogram([1], 0, 1, -2)


class CLibrary(unittest.TestCase):
    """fs_histogram must be implemented in the C library with the requested signature."""

    def setUp(self):
        self.lib = ctypes.CDLL(LIB)
        self.assertTrue(hasattr(self.lib, "fs_histogram"), "libfstats.so does not export fs_histogram")
        f = self.lib.fs_histogram
        f.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_double, ctypes.c_double,
                      ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)]
        f.restype = ctypes.c_int
        self.f = f

    def test_counts(self):
        xs = (ctypes.c_double * 6)(0.0, 0.5, 1.0, 3.0, 4.0, 4.5)
        counts = (ctypes.c_uint64 * 4)(7, 7, 7, 7)
        self.assertEqual(self.f(xs, 6, 0.0, 4.0, 4, counts), 0)
        self.assertEqual(list(counts), [2, 1, 0, 2])

    def test_error_leaves_counts(self):
        xs = (ctypes.c_double * 1)(1.0)
        counts = (ctypes.c_uint64 * 2)(7, 7)
        self.assertEqual(self.f(xs, 1, 0.0, 4.0, 0, counts), -1)
        self.assertEqual(self.f(xs, 1, 4.0, 4.0, 2, counts), -1)
        self.assertEqual(self.f(xs, 1, float("nan"), 4.0, 2, counts), -1)
        self.assertEqual(list(counts), [7, 7])


if __name__ == "__main__":
    unittest.main()
