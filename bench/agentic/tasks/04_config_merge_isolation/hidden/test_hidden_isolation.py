import os
import unittest

from layered import DEFAULTS, apply_env, deep_merge, load_config

CONFIGS = os.path.join(os.getcwd(), "tests", "configs")

EXPECTED_DEFAULTS = {
    "app": {"name": "service", "debug": False, "workers": 4, "timeout": 30.0},
    "db": {"host": "localhost", "port": 5432, "name": "app",
           "options": {"sslmode": "prefer", "connect_timeout": 10}},
    "cache": {"enabled": True, "ttl": 300},
    "features": {"beta": False, "flags": []},
    "allowed_hosts": ["localhost"],
}


class HiddenIsolation(unittest.TestCase):
    def tearDown(self):
        self.assertEqual(DEFAULTS, EXPECTED_DEFAULTS)

    def test_env_does_not_leak_into_later_loads(self):
        staging = load_config("staging", CONFIGS, environ={"APP_CACHE__TTL": "60", "APP_DB__OPTIONS__CONNECT_TIMEOUT": "3"})
        self.assertEqual(staging["cache"]["ttl"], 60)
        self.assertEqual(staging["db"]["options"]["connect_timeout"], 3)
        dev = load_config("dev", CONFIGS)
        self.assertEqual(dev["cache"]["ttl"], 300)
        self.assertEqual(dev["db"]["options"]["connect_timeout"], 10)
        prod = load_config("prod", CONFIGS)
        self.assertEqual(prod["db"]["options"]["connect_timeout"], 10)

    def test_mutating_result_does_not_leak(self):
        cfg = load_config("dev", CONFIGS)
        cfg["allowed_hosts"].append("evil.example")
        cfg["features"]["flags"].append("x")
        cfg["cache"]["ttl"] = 1
        cfg["db"]["options"]["sslmode"] = "disable"
        cfg["app"]["name"] = "changed"
        again = load_config("dev", CONFIGS)
        self.assertEqual(again["allowed_hosts"], ["localhost"])
        self.assertEqual(again["features"], {"beta": True, "flags": []})
        self.assertEqual(again["cache"]["ttl"], 300)
        self.assertEqual(again["db"]["options"]["sslmode"], "prefer")
        self.assertEqual(again["app"]["name"], "service")

    def test_extended_profile_results_independent(self):
        a = load_config("staging", CONFIGS)
        a["allowed_hosts"].append("x")
        a["db"]["options"]["sslmode"] = "disable"
        b = load_config("staging", CONFIGS)
        self.assertEqual(b["allowed_hosts"], ["example.com", "www.example.com"])
        self.assertEqual(b["db"]["options"]["sslmode"], "require")

    def test_deep_merge_result_shares_nothing(self):
        base = {"a": {"b": [1], "n": {"m": 1}}, "c": [1], "s": "x"}
        over = {"d": {"e": [2]}, "f": [3], "a": {"g": {"h": 1}}}
        r = deep_merge(base, over)
        self.assertEqual(r, {"a": {"b": [1], "n": {"m": 1}, "g": {"h": 1}}, "c": [1], "s": "x",
                             "d": {"e": [2]}, "f": [3]})
        r["a"]["b"].append(9)
        r["a"]["n"]["m"] = 9
        r["a"]["g"]["h"] = 9
        r["c"].append(9)
        r["d"]["e"].append(9)
        r["f"].append(9)
        self.assertEqual(base, {"a": {"b": [1], "n": {"m": 1}}, "c": [1], "s": "x"})
        self.assertEqual(over, {"d": {"e": [2]}, "f": [3], "a": {"g": {"h": 1}}})

    def test_bool_env_values(self):
        for text, want in [("false", False), ("False", False), ("NO", False), ("off", False), ("0", False),
                           ("true", True), ("Yes", True), ("ON", True), ("1", True), (" true ", True)]:
            cfg = {"app": {"debug": not want}}
            self.assertIs(apply_env(cfg, {"APP_APP__DEBUG": text}), cfg)
            self.assertIs(cfg["app"]["debug"], want, text)
        with self.assertRaises(ValueError):
            apply_env({"debug": False}, {"APP_DEBUG": "maybe"})

    def test_debug_false_via_loader(self):
        cfg = load_config("dev", CONFIGS, environ={"APP_APP__DEBUG": "false", "APP_FEATURES__BETA": "off"})
        self.assertIs(cfg["app"]["debug"], False)
        self.assertIs(cfg["features"]["beta"], False)
        self.assertIs(load_config("dev", CONFIGS)["app"]["debug"], True)


if __name__ == "__main__":
    unittest.main()
