import unittest

from helpers import load_fixture
from mailer import config, templates


class TemplateTests(unittest.TestCase):
    def test_settings(self):
        s = templates.template_settings(load_fixture())
        self.assertEqual((s.default_locale, s.locales, s.strict), ("de", ["de", "en"], True))
        self.assertTrue(s.directory.endswith("templates"))

    def test_strict_rejects_unknown_locale(self):
        with self.assertRaises(config.ConfigError):
            templates.pick_locale("fr", load_fixture())

    def test_lenient_falls_back_to_default(self):
        cfg = load_fixture()
        cfg["templates"]["strict"] = "no"
        self.assertEqual(templates.pick_locale("fr", cfg), "de")
        self.assertEqual(templates.pick_locale("en", cfg), "en")

    def test_render(self):
        text = templates.render("welcome", "de", {"name": "Ada", "product": "Mailer"}, load_fixture())
        self.assertEqual(text, "Hallo Ada,\n\nwillkommen bei Mailer!\n")

    def test_default_locales(self):
        cfg = load_fixture()
        cfg.remove_option("templates", "locales")
        self.assertEqual(templates.template_settings(cfg).locales, ["en"])
