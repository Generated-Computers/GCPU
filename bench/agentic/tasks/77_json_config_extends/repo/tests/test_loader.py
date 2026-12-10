import os
import unittest

from svcconf import ConfigError, load_config

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs")


def cfg(name, env=None):
    return load_config(os.path.join(CONFIGS, name), env={} if env is None else env)


class LoaderTest(unittest.TestCase):
    def test_base_defaults(self):
        c = cfg("base.json")
        self.assertEqual(c["service"]["port"], 8080)
        self.assertEqual(c["db"]["pool"], {"min": 1, "max": 10})
        self.assertNotIn("tls", c)

    def test_prod_keeps_other_db_settings(self):
        c = cfg("prod.json")
        self.assertEqual(c["db"]["host"], "db.prod.internal")
        self.assertEqual(c["db"]["port"], 5432)
        self.assertEqual(c["db"]["pool"], {"min": 1, "max": 50})
        self.assertNotIn("extends", c)

    def test_dev_deletes_pool(self):
        c = cfg("local/dev.json")
        self.assertNotIn("pool", c["db"])
        self.assertEqual(c["db"]["name"], "orders_dev")

    def test_missing_file(self):
        with self.assertRaises(ConfigError):
            cfg("nope.json")


if __name__ == "__main__":
    unittest.main()
