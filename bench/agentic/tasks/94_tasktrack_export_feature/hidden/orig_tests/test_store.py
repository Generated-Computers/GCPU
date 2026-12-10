import json
import os

from helpers import StoreCase
from tasktrack import store as store_mod


class StoreTests(StoreCase):
    def test_select_sorts_by_id(self):
        s = store_mod.Store(self.path)
        self.assertEqual([t.id for t in s.select("all")], [1, 2, 3, 4])
        self.assertEqual([t.id for t in s.select("open")], [2, 3, 4])
        self.assertEqual([t.id for t in s.select("done")], [1])

    def test_missing_file_is_empty(self):
        s = store_mod.Store(os.path.join(self.dir, "new.json"))
        self.assertEqual(s.tasks, [])
        self.assertEqual(s.next_id, 1)

    def test_resolve_path(self):
        old = os.environ.pop(store_mod.ENV_VAR, None)
        try:
            self.assertEqual(store_mod.resolve_path(None), "tasktrack.json")
            os.environ[store_mod.ENV_VAR] = "/tmp/x.json"
            self.assertEqual(store_mod.resolve_path(None), "/tmp/x.json")
            self.assertEqual(store_mod.resolve_path("a.json"), "a.json")
        finally:
            os.environ.pop(store_mod.ENV_VAR, None)
            if old is not None:
                os.environ[store_mod.ENV_VAR] = old

    def test_save_round_trip(self):
        s = store_mod.Store(self.path)
        s.add("New", "2024-06-01", ["x"])
        s.save()
        with open(self.path) as f:
            data = json.load(f)
        self.assertEqual(data["next_id"], 6)
        self.assertEqual(len(data["tasks"]), 5)
