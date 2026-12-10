import unittest

from pagekit import InvalidPage, Paginator


class TestPaginator(unittest.TestCase):
    def test_partial_last_page(self):
        p = Paginator(range(23), 10)
        self.assertEqual(p.num_pages, 3)
        self.assertEqual(list(p.page_range), [1, 2, 3])
        last = p.page(3)
        self.assertEqual(list(last), [20, 21, 22])
        self.assertFalse(last.has_next)
        self.assertEqual((last.start_index, last.end_index), (21, 23))

    def test_first_page(self):
        page = Paginator("abcdefg", 3).page(1)
        self.assertEqual(list(page), ["a", "b", "c"])
        self.assertTrue(page.has_next)
        self.assertFalse(page.has_previous)
        self.assertEqual(page.next_page_number, 2)

    def test_invalid(self):
        p = Paginator(range(5), 2)
        for bad in (0, -1, "x", None, 1.5):
            with self.assertRaises(InvalidPage):
                p.page(bad)
        self.assertEqual(p.page("2").number, 2)

    def test_empty(self):
        p = Paginator([], 10)
        self.assertEqual(p.num_pages, 1)
        page = p.page(1)
        self.assertEqual((len(page), page.start_index, page.end_index), (0, 0, 0))

    def test_get_page_fallbacks(self):
        p = Paginator(range(7), 3)
        self.assertEqual(p.get_page("x").number, 1)
        self.assertEqual(p.get_page(-4).number, 1)
        self.assertEqual(list(p.get_page(50)), [6])


if __name__ == "__main__":
    unittest.main()
