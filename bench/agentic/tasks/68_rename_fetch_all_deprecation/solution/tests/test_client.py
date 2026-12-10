import unittest

from pagerkit import Client, FakeTransport, NotFound


def make_client(n=7):
    transport = FakeTransport({"items": [{"id": i, "kind": "odd" if i % 2 else "even"} for i in range(1, n + 1)]})
    return Client(transport), transport


class ListItemsTest(unittest.TestCase):
    def test_default_batch_size(self):
        client, transport = make_client()
        self.assertEqual([r["id"] for r in client.list_items("items")], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(transport.calls, [("items", 0, 50)])

    def test_batch_size(self):
        client, transport = make_client()
        self.assertEqual(len(client.list_items("items", batch_size=3)), 7)
        self.assertEqual(transport.calls, [("items", 0, 3), ("items", 3, 3), ("items", 6, 3)])

    def test_filters(self):
        client, _ = make_client()
        self.assertEqual([r["id"] for r in client.list_items("items", 2, {"kind": "even"})], [2, 4, 6])

    def test_invalid_batch_size(self):
        client, _ = make_client()
        with self.assertRaises(ValueError):
            client.list_items("items", batch_size=0)
        with self.assertRaises(ValueError):
            client.list_items("items", batch_size=101)


class GetCountTest(unittest.TestCase):
    def test_get(self):
        client, _ = make_client()
        self.assertEqual(client.get("items", 4), {"id": 4, "kind": "even"})
        with self.assertRaises(NotFound):
            client.get("items", 99)

    def test_count(self):
        client, _ = make_client(250)
        self.assertEqual(client.count("items"), 250)
        self.assertEqual(client.count("items", {"kind": "odd"}), 125)


if __name__ == "__main__":
    unittest.main()
