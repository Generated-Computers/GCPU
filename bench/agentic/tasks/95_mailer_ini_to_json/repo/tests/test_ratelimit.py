import unittest

from helpers import load_fixture
from mailer.ratelimit import RateLimiter


class RateLimitTests(unittest.TestCase):
    def test_from_config(self):
        r = RateLimiter.from_config(load_fixture())
        self.assertEqual((r.per_minute, r.burst, r.exempt_domains), (5, 0, ["test.local"]))

    def test_allow(self):
        r = RateLimiter.from_config(load_fixture())
        self.assertTrue(r.allow("bob@example.com", 4))
        self.assertFalse(r.allow("bob@example.com", 5))
        self.assertTrue(r.allow("ci@TEST.local", 500))

    def test_defaults(self):
        cfg = load_fixture()
        for key in ("burst", "exempt_domains"):
            cfg.remove_option("ratelimit", key)
        r = RateLimiter.from_config(cfg)
        self.assertEqual((r.burst, r.exempt_domains), (10, []))
