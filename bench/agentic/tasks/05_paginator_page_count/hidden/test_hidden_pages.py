import os
import subprocess
import sys
import tempfile
import unittest

from pagekit import InvalidPage, Paginator


class HiddenPageCount(unittest.TestCase):
    def test_num_pages_table(self):
        cases = [
            # count, per_page, orphans, allow_empty, expected
            (0, 5, 0, True, 1), (0, 5, 0, False, 0), (0, 5, 2, True, 1),
            (1, 5, 0, True, 1), (5, 5, 0, True, 1), (10, 5, 0, True, 2), (11, 5, 0, True, 3),
            (100, 10, 0, True, 10), (101, 10, 0, True, 11), (7, 1, 0, True, 7),
            (11, 5, 1, True, 2), (12, 5, 1, True, 3), (10, 5, 1, True, 2), (6, 5, 1, True, 1),
            (3, 5, 3, True, 1), (3, 5, 9, True, 1), (13, 5, 3, True, 2), (14, 5, 3, True, 3),
        ]
        for count, per_page, orphans, allow_empty, want in cases:
            p = Paginator(range(count), per_page, orphans=orphans, allow_empty_first_page=allow_empty)
            self.assertEqual(p.num_pages, want, (count, per_page, orphans, allow_empty))
            self.assertEqual(list(p.page_range), list(range(1, want + 1)))

    def test_exact_multiple(self):
        p = Paginator(range(10), 5)
        last = p.page(2)
        self.assertEqual(list(last), [5, 6, 7, 8, 9])
        self.assertFalse(last.has_next)
        self.assertEqual((last.start_index, last.end_index), (6, 10))
        with self.assertRaises(InvalidPage):
            p.page(3)
        with self.assertRaises(InvalidPage):
            last.next_page_number
        self.assertEqual(p.get_page(99).number, 2)

    def test_orphans_absorbed(self):
        p = Paginator(range(1, 12), 5, orphans=1)
        last = p.page(2)
        self.assertEqual(list(last), [6, 7, 8, 9, 10, 11])
        self.assertFalse(last.has_next)
        self.assertEqual((last.start_index, last.end_index), (6, 11))
        with self.assertRaises(InvalidPage):
            p.page(3)
        self.assertEqual(list(p.get_page(3)), [6, 7, 8, 9, 10, 11])

    def test_all_items_exactly_once(self):
        for count in range(0, 23):
            for per_page in (1, 2, 3, 5):
                for orphans in (0, 1, 2):
                    p = Paginator(range(count), per_page, orphans=orphans)
                    seen = []
                    for n in p.page_range:
                        seen.extend(p.page(n))
                    self.assertEqual(seen, list(range(count)), (count, per_page, orphans))

    def test_empty_without_first_page(self):
        p = Paginator([], 3, allow_empty_first_page=False)
        with self.assertRaises(InvalidPage):
            p.page(1)


class HiddenCli(unittest.TestCase):
    def run_cli(self, nlines, *args):
        fd, path = tempfile.mkstemp(suffix=".txt")
        os.close(fd)
        try:
            with open(path, "w") as fh:
                fh.write("".join("line%d\n" % i for i in range(1, nlines + 1)))
            p = subprocess.run([sys.executable, "-m", "pagekit", path] + list(args), cwd=os.getcwd(),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            return p.returncode, p.stdout, p.stderr
        finally:
            os.remove(path)

    def test_last_page_footer(self):
        code, out, _ = self.run_cli(10, "--per-page", "5", "--page", "2")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), ["line6", "line7", "line8", "line9", "line10",
                                            "Page 2 of 2 (items 6-10 of 10)"])

    def test_page_past_end(self):
        code, out, err = self.run_cli(10, "--per-page", "5", "--page", "3")
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("error:"), err)

    def test_orphans_footer(self):
        code, out, _ = self.run_cli(11, "--per-page", "5", "--page", "2", "--orphans", "1")
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[-1], "Page 2 of 2 (items 6-11 of 11)")


if __name__ == "__main__":
    unittest.main()
