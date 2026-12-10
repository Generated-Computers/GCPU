import os
import unittest
from unittest import mock

from helpers import FIXTURE, ROOT, load_fixture
from mailer import config, ratelimit


class ConfigTests(unittest.TestCase):
    def test_load_fixture(self):
        cfg = load_fixture()
        self.assertEqual(cfg["smtp"]["host"], "localhost")
        self.assertEqual(cfg["queue"]["max_retries"], "3")

    def test_env_var_overrides_default(self):
        with mock.patch.dict(os.environ, {config.ENV_VAR: FIXTURE}):
            self.assertEqual(config.settings_path(), FIXTURE)
            self.assertEqual(config.load_settings()["smtp"]["port"], "2525")

    def test_explicit_path_wins(self):
        with mock.patch.dict(os.environ, {config.ENV_VAR: "/nonexistent/settings"}):
            self.assertEqual(config.load_settings(FIXTURE)["ratelimit"]["burst"], "0")

    def test_default_is_the_project_file(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config.settings_path(), os.path.join(ROOT, "settings.ini"))
            self.assertEqual(config.load_settings()["smtp"]["host"], "smtp.example.com")

    def test_missing_file(self):
        with self.assertRaises(config.ConfigError):
            config.load_settings("/nonexistent/settings")

    def test_missing_section(self):
        cfg = load_fixture()
        cfg.remove_section("ratelimit")
        with self.assertRaises(config.ConfigError):
            ratelimit.RateLimiter.from_config(cfg)

    def test_project_path(self):
        self.assertEqual(config.project_path("var/q"), os.path.join(ROOT, "var/q"))
        self.assertEqual(config.project_path("/abs/q"), "/abs/q")
