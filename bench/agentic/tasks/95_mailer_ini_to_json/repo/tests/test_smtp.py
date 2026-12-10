import unittest

from helpers import load_fixture
from mailer import smtp


class SmtpTests(unittest.TestCase):
    def test_fixture_values(self):
        s = smtp.smtp_settings(load_fixture())
        self.assertEqual(s, smtp.SmtpSettings("localhost", 2525, False, None, "MAILER_SMTP_PASSWORD", 3.0))

    def test_defaults(self):
        cfg = load_fixture()
        for key in ("host", "port", "use_tls", "timeout"):
            cfg.remove_option("smtp", key)
        s = smtp.smtp_settings(cfg)
        self.assertEqual((s.host, s.port, s.use_tls, s.timeout), ("localhost", 25, False, 30.0))

    def test_describe(self):
        self.assertEqual(smtp.describe(load_fixture()), "localhost:2525 (plain, timeout 3s)")
