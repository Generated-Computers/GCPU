import unittest

from fakes import FakeTransport
from webfetch import Client, PermanentError, TransientError


class TestClient(unittest.TestCase):
    def test_ok(self):
        t = FakeTransport([200])
        self.assertEqual(Client(t, base_url="http://h/api/", timeout=3).get("/items"), "ok-1")
        self.assertEqual(t.calls, [("http://h/api/items", 3)])

    def test_absolute_url(self):
        t = FakeTransport([204])
        Client(t, base_url="http://h").get("https://other/x")
        self.assertEqual(t.calls[0][0], "https://other/x")

    def test_errors(self):
        for status, exc in [(500, TransientError), (503, TransientError), (429, TransientError),
                            (404, PermanentError), (400, PermanentError)]:
            with self.assertRaises(exc):
                Client(FakeTransport([status])).get("http://h/x")

    def test_oserror_is_transient(self):
        with self.assertRaises(TransientError) as cm:
            Client(FakeTransport([TimeoutError("timed out")])).get("http://h/x")
        self.assertIn("timed out", str(cm.exception))

    def test_bad_timeout(self):
        with self.assertRaises(ValueError):
            Client(FakeTransport([]), timeout=0)


if __name__ == "__main__":
    unittest.main()
