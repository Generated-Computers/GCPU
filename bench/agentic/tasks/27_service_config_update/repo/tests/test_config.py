import json
import logging.config
import os
import unittest

from pagerelay.config import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestConfig(unittest.TestCase):
    def test_app_ini_loads(self):
        cfg = load_config(os.path.join(ROOT, "config", "app.ini"))
        self.assertIsInstance(cfg["server"]["port"], int)
        self.assertIsInstance(cfg["database"]["pool_size"], int)
        self.assertTrue(cfg["database"]["url"].startswith("postgresql://"))

    def test_logging_json_is_valid(self):
        with open(os.path.join(ROOT, "config", "logging.json")) as f:
            conf = json.load(f)
        logging.config.dictConfig(conf)
        self.assertEqual(conf["version"], 1)

    def test_compose_mentions_app(self):
        with open(os.path.join(ROOT, "deploy", "compose.yml")) as f:
            text = f.read()
        self.assertIn("pagerelay:", text)


if __name__ == "__main__":
    unittest.main()
