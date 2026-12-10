"""Hidden behaviour tests: every module honours a JSON settings file given by $MAILER_SETTINGS, with defaults."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mailer import config, logsetup, queue, ratelimit, smtp, templates  # noqa: E402


class Base(unittest.TestCase):
    CFG = None

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        tpl = os.path.join(self.dir, "tpl")
        for loc, text in (("en", "Hi $name"), ("nl", "Hallo $name")):
            os.makedirs(os.path.join(tpl, loc))
            with open(os.path.join(tpl, loc, "welcome.txt"), "w") as f:
                f.write(text)
        cfg = json.loads(json.dumps(self.CFG).replace("@TPL@", tpl))
        self.cfg = cfg
        self.path = os.path.join(self.dir, "mailer settings.json")
        with open(self.path, "w") as f:
            json.dump(cfg, f)
        p = mock.patch.dict(os.environ, {"MAILER_SETTINGS": self.path})
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        shutil.rmtree(self.dir)


class FullSettings(Base):
    CFG = {
        "smtp": {"host": "relay.internal", "port": 2525, "use_tls": False, "username": "ops", "timeout": 5},
        "queue": {"directory": "spool", "max_retries": 2, "retry_delays": [5, 50], "dead_letter": True},
        "templates": {"directory": "@TPL@", "locales": ["en", "nl"], "strict": False},
        "ratelimit": {"per_minute": 10, "exempt_domains": ["Corp.Example"]},
        "logging": {"level": "debug", "json": True},
    }

    def test_load_config_env(self):
        self.assertEqual(config.load_config(), self.cfg)

    def test_explicit_path_wins(self):
        other = os.path.join(self.dir, "other.json")
        with open(other, "w") as f:
            json.dump({"smtp": {"host": "x"}}, f)
        self.assertEqual(config.load_config(other), {"smtp": {"host": "x"}})

    def test_default_path(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with open(os.path.join(ROOT, "config.json")) as f:
                self.assertEqual(config.load_config(), json.load(f))

    def test_missing_file(self):
        with self.assertRaises(config.ConfigError):
            config.load_config(os.path.join(self.dir, "nope.json"))

    def test_smtp(self):
        self.assertEqual(smtp.smtp_settings(), ("relay.internal", 2525, False, "ops", "MAILER_SMTP_PASSWORD", 5.0))
        self.assertEqual(smtp.describe(), "relay.internal:2525 (plain, timeout 5s)")
        self.assertEqual(smtp.smtp_settings(self.cfg).port, 2525)

    def test_queue(self):
        self.assertEqual(queue.queue_policy(), (os.path.join(ROOT, "spool"), 2, [5, 50], True))
        self.assertEqual([queue.next_delay(a) for a in (1, 2, 3)], [5, 50, None])
        self.assertEqual(queue.give_up_action(), "dead-letter")

    def test_templates(self):
        s = templates.template_settings()
        self.assertEqual((s.default_locale, s.locales, s.strict), ("en", ["en", "nl"], False))
        self.assertEqual(templates.pick_locale("fr"), "en")
        self.assertEqual(templates.render("welcome", "nl", {"name": "Ada"}), "Hallo Ada")
        self.assertEqual(templates.render("welcome", "xx", {"name": "Ada"}, self.cfg), "Hi Ada")

    def test_ratelimit(self):
        r = ratelimit.RateLimiter.from_config()
        self.assertEqual((r.per_minute, r.burst, r.exempt_domains), (10, 10, ["corp.example"]))
        self.assertTrue(r.allow("a@b.org", 19))
        self.assertFalse(r.allow("a@b.org", 20))
        self.assertTrue(r.allow("x@CORP.example", 999))

    def test_logging(self):
        self.assertEqual(logsetup.log_settings(), ("DEBUG", None, "%(levelname)s %(message)s", True))
        buf = io.StringIO()
        logsetup.configure(stream=buf).debug("hi %d", 3)
        self.assertEqual(json.loads(buf.getvalue()), {"level": "DEBUG", "logger": "mailer", "message": "hi 3"})

    def test_main(self):
        r = subprocess.run([sys.executable, "-m", "mailer"], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), [
            "smtp: relay.internal:2525 (plain, timeout 5s)",
            "queue: 2 retries, delays 5,50, then dead-letter",
            "templates: en,nl (default en)",
            "ratelimit: 10/min + 10 burst, exempt: corp.example",
            "logging: DEBUG (json)",
        ])


class Defaults(Base):
    CFG = {"smtp": {}, "queue": {}, "templates": {}, "ratelimit": {}, "logging": {}}

    def test_all_defaults(self):
        self.assertEqual(smtp.smtp_settings(), ("localhost", 25, False, None, "MAILER_SMTP_PASSWORD", 30.0))
        self.assertEqual(queue.queue_policy(), (os.path.join(ROOT, "var/queue"), 3, [60], True))
        self.assertEqual(templates.template_settings(), (os.path.join(ROOT, "templates"), "en", ["en"], False))
        r = ratelimit.RateLimiter.from_config()
        self.assertEqual((r.per_minute, r.burst, r.exempt_domains), (60, 10, []))
        self.assertEqual(logsetup.log_settings(), ("INFO", None, "%(levelname)s %(message)s", False))
        self.assertEqual([queue.next_delay(a) for a in (1, 3, 4)], [60, 60, None])

    def test_text_log_format(self):
        cfg = config.load_config()
        cfg["logging"] = {"level": "Warning", "format": "[%(levelname)s] %(name)s %(message)s"}
        buf = io.StringIO()
        log = logsetup.configure(cfg, stream=buf)
        log.info("no")
        log.warning("yes")
        self.assertEqual(buf.getvalue(), "[WARNING] mailer yes\n")


class MissingSections(Base):
    CFG = {"smtp": {"host": "h"}}

    def test_missing_section_is_config_error(self):
        self.assertEqual(smtp.smtp_settings().host, "h")
        for fn in (queue.queue_policy, templates.template_settings, ratelimit.RateLimiter.from_config,
                   logsetup.log_settings):
            with self.assertRaises(config.ConfigError, msg=fn.__qualname__):
                fn()

    def test_main_missing_file(self):
        env = dict(os.environ, MAILER_SETTINGS=os.path.join(self.dir, "missing.json"))
        r = subprocess.run([sys.executable, "-m", "mailer"], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        self.assertEqual(r.returncode, 1)
