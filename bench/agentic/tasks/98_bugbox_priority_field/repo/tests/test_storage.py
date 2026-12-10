import os
import tempfile
import unittest

from bugbox import storage
from bugbox.models import Issue


class StorageTest(unittest.TestCase):
    def test_missing_file_is_empty(self):
        self.assertEqual(storage.load("/nonexistent/x.jsonl"), [])

    def test_save_sorts_and_round_trips(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "db.jsonl")
            issues = [Issue(2, "b"), Issue(1, "a", labels=["x"])]
            storage.save(path, issues)
            self.assertEqual([i.id for i in storage.load(path)], [1, 2])
            self.assertEqual(storage.next_id(storage.load(path)), 3)

    def test_bad_record(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "db.jsonl")
            with open(path, "w") as fh:
                fh.write('{"id": 1, "title": "ok"}\n{"title": "no id"}\n')
            with self.assertRaises(storage.StorageError) as cm:
                storage.load(path)
            self.assertIn(":2:", str(cm.exception))

    def test_get(self):
        with self.assertRaises(storage.NotFound):
            storage.get([Issue(1, "a")], 2)


if __name__ == "__main__":
    unittest.main()
