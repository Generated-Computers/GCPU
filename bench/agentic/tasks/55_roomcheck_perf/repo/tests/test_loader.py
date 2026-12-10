import os
import shutil
import tempfile
import unittest
from datetime import datetime

from roomcheck import LoadError, load_bookings

HERE = os.path.dirname(os.path.abspath(__file__))


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir)

    def write(self, text):
        p = os.path.join(self.dir, "b.csv")
        with open(p, "w") as f:
            f.write(text)
        return p

    def test_sample(self):
        bs = load_bookings(os.path.join(HERE, "..", "data", "sample.csv"))
        self.assertEqual(len(bs), 11)
        self.assertEqual(bs[0].id, "r1")
        self.assertEqual(bs[6].end, datetime(2024, 3, 5, 1, 0))

    def check_error(self, text, msg):
        with self.assertRaises(LoadError) as cm:
            load_bookings(self.write(text))
        self.assertEqual(str(cm.exception), msg)

    def test_errors(self):
        self.check_error("id,room,from,to\n", "line 1: expected header id,room,start,end")
        self.check_error("id,room,start,end\na,X,2024-01-01T09:00\n", "line 2: expected 4 fields, got 3")
        self.check_error("id,room,start,end\na,X,2024-01-01T09:00,2024-01-01T10:00\n\n"
                         "a,Y,2024-01-01T09:00,2024-01-01T10:00\n", "line 4: duplicate id 'a'")
        self.check_error("id,room,start,end\na,X,2024-01-01 09:00,2024-01-01T10:00\n",
                         "line 2: bad time '2024-01-01 09:00'")
        self.check_error("id,room,start,end\na,X,2024-01-01T09:00,2024-01-01T09:00\n",
                         "line 2: booking a does not end after it starts")


if __name__ == "__main__":
    unittest.main()
