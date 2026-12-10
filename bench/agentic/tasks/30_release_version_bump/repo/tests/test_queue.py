import configparser
import os
import unittest

import tinyqueue
from tinyqueue import QueueEmpty, QueueFull, TinyQueue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestQueue(unittest.TestCase):
    def test_order(self):
        q = TinyQueue([5, 1, 3])
        q.push(2)
        self.assertEqual([q.pop() for _ in range(4)], [1, 2, 3, 5])

    def test_key_and_peek_n(self):
        q = TinyQueue(["ccc", "a", "bb"], key=len)
        self.assertEqual(q.peek_n(2), ["a", "bb"])
        self.assertEqual(len(q), 3)

    def test_limits(self):
        q = TinyQueue(maxsize=1)
        q.push(1)
        with self.assertRaises(QueueFull):
            q.push(2)
        q.clear()
        with self.assertRaises(QueueEmpty):
            q.pop()

    def test_version_matches_setup_cfg(self):
        cp = configparser.ConfigParser()
        cp.read(os.path.join(ROOT, "setup.cfg"))
        self.assertEqual(tinyqueue.__version__, cp["metadata"]["version"])


if __name__ == "__main__":
    unittest.main()
