import unittest

from bugbox.table import format_table


class TableTest(unittest.TestCase):
    def test_format(self):
        self.assertEqual(format_table(["ID", "NAME"], [["1", "alpha"], ["10", "b"]]),
                         "ID  NAME\n--  -----\n1   alpha\n10  b")

    def test_header_wider_than_cells(self):
        self.assertEqual(format_table(["STATUS", "X"], [["ok", "y"]]),
                         "STATUS  X\n------  -\nok      y")


if __name__ == "__main__":
    unittest.main()
