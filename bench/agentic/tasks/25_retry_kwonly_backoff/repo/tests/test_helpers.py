import unittest

from fetchkit import Client, check_all, mirror_all, upload


class TestHelpers(unittest.TestCase):
    def test_client(self):
        calls = []

        def transport(url):
            calls.append(url)
            if len(calls) == 1:
                raise TimeoutError()
            return b"hello"

        sleeps = []
        c = Client(transport, sleep=sleeps.append)
        self.assertEqual(c.get_text("u"), "hello")
        self.assertEqual((c.requests, sleeps), (2, [0.2]))

    def test_mirror(self):
        store = {}

        def fetch(url):
            if url == "bad":
                raise ValueError(url)
            return url.upper()

        self.assertEqual(mirror_all(["a", "bad", "b"], fetch, store, sleep=lambda s: None), ["bad"])
        self.assertEqual(store, {"a": "A", "b": "B"})

    def test_upload(self):
        self.assertEqual(upload(b"x", lambda b: len(b), sleep=lambda s: None), 1)
        with self.assertRaises(ValueError):
            upload(b"", len)

    def test_health(self):
        res = check_all({"db": lambda: True, "cache": lambda: 1 / 0}, sleep=lambda s: None)
        self.assertEqual(res, {"cache": False, "db": True})


if __name__ == "__main__":
    unittest.main()
