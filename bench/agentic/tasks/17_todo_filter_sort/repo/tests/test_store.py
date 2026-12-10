import os
import tempfile
import unittest

from todo import Store


class TestStore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self._tmp.name, "todo.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_add_and_reload(self):
        s = Store(self.path)
        s.add("one")
        s.add("two", priority=1, due="2024-02-03", tags=["a", "b"])
        again = Store(self.path)
        self.assertEqual([t.title for t in again.all()], ["one", "two"])
        self.assertEqual(again.get(2).tags, ["a", "b"])
        self.assertEqual(again.get(2).due, "2024-02-03")

    def test_complete_remove(self):
        s = Store(self.path)
        s.add("one")
        s.add("two")
        s.complete(1)
        s.remove(2)
        self.assertEqual([(t.id, t.done) for t in Store(self.path).all()], [(1, True)])
        self.assertEqual(s.add("three").id, 2)

    def test_validation(self):
        s = Store(self.path)
        with self.assertRaises(ValueError):
            s.add("x", priority=4)
        with self.assertRaises(ValueError):
            s.add("x", due="3.5.2024")
        with self.assertRaises(KeyError):
            s.complete(7)


if __name__ == "__main__":
    unittest.main()
