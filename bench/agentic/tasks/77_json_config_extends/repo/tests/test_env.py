import os
import unittest

from svcconf import ConfigError, load_config

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "base.json")


class EnvTest(unittest.TestCase):
    def test_int_override(self):
        c = load_config(BASE, env={"SVC__DB__PORT": "6432"})
        self.assertEqual(c["db"]["port"], 6432)

    def test_string_override(self):
        c = load_config(BASE, env={"SVC__REGION": "ap-south-1", "HOME": "/root"})
        self.assertEqual(c["region"], "ap-south-1")

    def test_bad_int(self):
        with self.assertRaises(ConfigError):
            load_config(BASE, env={"SVC__DB__PORT": "fast"})


if __name__ == "__main__":
    unittest.main()
