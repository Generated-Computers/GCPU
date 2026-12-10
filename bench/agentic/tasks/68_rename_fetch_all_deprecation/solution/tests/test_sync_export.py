import io
import unittest

from pagerkit import Client, FakeTransport
from pagerkit.export import export_csv
from pagerkit.stats import count_by, top_values
from pagerkit.sync import sync_resource


class SyncTest(unittest.TestCase):
    def test_sync(self):
        data = {"users": [{"id": 1, "n": "a"}, {"id": 2, "n": "b"}, {"id": 3, "n": "c"}]}
        transport = FakeTransport(data)
        client = Client(transport)
        store = {}
        self.assertEqual(sync_resource(client, "users", store, batch_size=2), {"added": 3, "updated": 0, "removed": 0})
        self.assertEqual(transport.calls, [("users", 0, 2), ("users", 2, 2)])
        data["users"] = [{"id": 1, "n": "A"}, {"id": 3, "n": "c"}, {"id": 4, "n": "d"}]
        self.assertEqual(sync_resource(client, "users", store), {"added": 1, "updated": 1, "removed": 1})
        self.assertEqual(sorted(store), [1, 3, 4])


class ExportTest(unittest.TestCase):
    def test_export(self):
        transport = FakeTransport({"t": [{"id": 1, "x": "a,b"}, {"id": 2}]})
        out = io.StringIO()
        self.assertEqual(export_csv(Client(transport), "t", ["id", "x"], out, batch_size=1), 2)
        self.assertEqual(out.getvalue(), 'id,x\n1,"a,b"\n2,\n')
        self.assertEqual(len(transport.calls), 2)


class StatsTest(unittest.TestCase):
    def test_count_and_top(self):
        client = Client(FakeTransport({"t": [{"id": i, "c": "xyzzx"[i % 5]} for i in range(10)]}))
        self.assertEqual(count_by(client, "t", "c"), {"x": 4, "y": 2, "z": 4})
        self.assertEqual(top_values(client, "t", "c", 2), [("x", 4), ("z", 4)])


if __name__ == "__main__":
    unittest.main()
