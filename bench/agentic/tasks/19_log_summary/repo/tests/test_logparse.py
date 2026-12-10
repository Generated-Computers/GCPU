import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.logparse import parse_line, read_log  # noqa: E402


class TestParse(unittest.TestCase):
    def test_line(self):
        self.assertEqual(parse_line("2024-06-01T00:00:07Z 10.0.3.17 GET /api/items?page=2 200 87ms 1532\n"),
                         {"ts": "2024-06-01T00:00:07Z", "ip": "10.0.3.17", "method": "GET",
                          "path": "/api/items?page=2", "status": 200, "latency_ms": 87, "bytes": 1532})

    def test_rejects(self):
        for line in ["", "# comment", "2024-06-01T00:00:07Z 10.0.3.17 GET /x", "garbage",
                     "2024-06-01T00:00:07Z 10.0.3.17 GET /x - 5ms 0"]:
            self.assertIsNone(parse_line(line))

    def test_read_log(self):
        recs = list(read_log(os.path.join("data", "access-2024-06-01.log")))
        self.assertGreater(len(recs), 100)
        self.assertTrue(all(r["path"].startswith("/") for r in recs))


if __name__ == "__main__":
    unittest.main()
