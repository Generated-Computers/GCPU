import os
import unittest

from layered import ConfigError, load_config

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")


class TestLoader(unittest.TestCase):
    def test_dev(self):
        cfg = load_config("dev", CONFIGS)
        self.assertTrue(cfg["app"]["debug"])
        self.assertEqual(cfg["app"]["workers"], 1)
        self.assertEqual(cfg["db"]["host"], "localhost")

    def test_extends(self):
        cfg = load_config("staging", CONFIGS)
        self.assertEqual(cfg["db"]["host"], "db.internal")
        self.assertEqual(cfg["db"]["name"], "app_staging")
        self.assertEqual(cfg["db"]["options"], {"sslmode": "require", "connect_timeout": 10})
        self.assertEqual(cfg["app"]["workers"], 4)
        self.assertNotIn("extends", cfg)

    def test_env(self):
        cfg = load_config("prod", CONFIGS, environ={"APP_DB__PORT": "6432"})
        self.assertEqual(cfg["db"]["port"], 6432)

    def test_unknown(self):
        with self.assertRaises(ConfigError):
            load_config("nope", CONFIGS)


if __name__ == "__main__":
    unittest.main()
