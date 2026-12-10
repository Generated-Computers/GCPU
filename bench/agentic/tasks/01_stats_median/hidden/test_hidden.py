import unittest

from statkit import median


class Hidden(unittest.TestCase):
    def test_unsorted_odd(self):
        self.assertEqual(median([3, 1, 2]), 2)

    def test_unsorted_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)

    def test_does_not_mutate(self):
        data = [5, 3, 9, 1]
        median(data)
        self.assertEqual(data, [5, 3, 9, 1])

    def test_tuple_and_generator(self):
        self.assertEqual(median((9, 7, 8)), 8)
        self.assertEqual(median(x for x in [10, 30, 20]), 20)

    def test_empty(self):
        with self.assertRaises(ValueError):
            median([])


if __name__ == "__main__":
    unittest.main()
