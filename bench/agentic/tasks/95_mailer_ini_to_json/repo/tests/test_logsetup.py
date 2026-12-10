import io
import json
import unittest

from helpers import load_fixture
from mailer import logsetup


class LogSetupTests(unittest.TestCase):
    def test_settings(self):
        s = logsetup.log_settings(load_fixture())
        self.assertEqual(s, logsetup.LogSettings("WARNING", None, "%(levelname)s: %(message)s", False))

    def test_text_format(self):
        buf = io.StringIO()
        log = logsetup.configure(load_fixture(), stream=buf)
        log.info("not shown")
        log.warning("disk %s full", "/var")
        self.assertEqual(buf.getvalue(), "WARNING: disk /var full\n")

    def test_json_format(self):
        cfg = load_fixture()
        cfg["logging"]["json"] = "yes"
        buf = io.StringIO()
        logsetup.configure(cfg, stream=buf).error("boom")
        self.assertEqual(json.loads(buf.getvalue()), {"level": "ERROR", "logger": "mailer", "message": "boom"})
