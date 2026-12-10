import unittest
import warnings

from pagerkit import Client, FakeTransport


class DeprecatedApiTest(unittest.TestCase):
    def setUp(self):
        self.transport = FakeTransport({"items": [{"id": i} for i in range(5)]})
        self.client = Client(self.transport)

    def test_fetch_all_warns(self):
        with self.assertWarnsRegex(DeprecationWarning, r"use Client\.list_items\(\) instead"):
            items = self.client.fetch_all("items", page_size=2)
        self.assertEqual(len(items), 5)
        self.assertEqual(self.transport.calls[0], ("items", 0, 2))

    def test_page_size_alias_warns(self):
        with self.assertWarnsRegex(DeprecationWarning, "use 'batch_size' instead"):
            self.assertEqual(len(self.client.list_items("items", page_size=4)), 5)

    def test_both_names(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises(TypeError):
                self.client.list_items("items", batch_size=2, page_size=2)


if __name__ == "__main__":
    unittest.main()
