import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from svcconf import ConfigError, load_config

WS = os.path.abspath(".")
CONFIGS = os.path.join(WS, "configs")

BASE = {
    "service": {"name": "orders", "port": 8080, "debug": False, "workers": 4},
    "db": {"host": "localhost", "port": 5432, "name": "orders", "pool": {"min": 1, "max": 10}, "timeout": 2.5},
    "features": {"beta": True, "audit": False},
    "region": "us-east-1",
    "allowed_origins": ["http://localhost:3000"],
}
PROD = {
    "service": {"name": "orders", "port": 8080, "debug": False, "workers": 16},
    "db": {"host": "db.prod.internal", "port": 5432, "name": "orders", "pool": {"min": 1, "max": 50},
           "timeout": 2.5},
    "features": {"beta": False, "audit": False},
    "region": "us-east-1",
    "allowed_origins": ["https://shop.example.com"],
    "tls": {"cert": "/etc/tls/orders.pem", "key": "/etc/tls/orders.key"},
}
PROD_EU = {
    "service": {"name": "orders-eu", "port": 8080, "debug": False, "workers": 16},
    "db": {"host": "db.eu.internal", "port": 5432, "name": "orders", "pool": {"min": 1, "max": 50}, "timeout": 2.5},
    "features": {"beta": False, "audit": True},
    "region": "eu-west-1",
    "allowed_origins": ["https://shop.example.com"],
    "tls": {"cert": "/etc/tls/orders.pem", "key": "/etc/tls/orders.key"},
    "gdpr": {"retention_days": 30, "dpo_email": "dpo@example.eu"},
}
DEV = {
    "service": {"name": "orders", "port": 8080, "debug": True, "workers": 1},
    "db": {"host": "localhost", "port": 5432, "name": "orders_dev", "timeout": 2.5},
    "features": {"beta": True, "audit": False, "new_checkout": True},
    "region": "us-east-1",
    "allowed_origins": ["http://localhost:3000"],
}
EXPECTED = {"base.json": BASE, "prod.json": PROD, "prod-eu.json": PROD_EU, "local/dev.json": DEV}


def load(name, env=None):
    return load_config(os.path.join(CONFIGS, name), env={} if env is None else env)


class TmpDirTest(unittest.TestCase):
    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, name, data):
        path = os.path.join(self.tmp, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(data if isinstance(data, str) else json.dumps(data))
        return path


class ExampleFiles(TmpDirTest):
    def test_expected_from_other_cwd(self):
        os.chdir(self.tmp)
        for name, want in EXPECTED.items():
            self.assertEqual(load(name), want, name)

    def test_relative_paths_from_their_own_dir(self):
        os.chdir(CONFIGS)
        self.assertEqual(load_config("prod-eu.json", env={}), PROD_EU)
        os.chdir(os.path.join(CONFIGS, "local"))
        self.assertEqual(load_config("dev.json", env={}), DEV)
        self.assertEqual(load_config("../prod.json", env={}), PROD)


class FreshResults(unittest.TestCase):
    def test_loading_one_config_does_not_change_another(self):
        for first in ["prod.json", "prod-eu.json", "local/dev.json", "base.json"]:
            load(first)
            for name, want in EXPECTED.items():
                self.assertEqual(load(name), want, "%s after loading %s" % (name, first))

    def test_mutating_a_result(self):
        for name, want in EXPECTED.items():
            c = load(name)
            c["db"]["host"] = "mutated"
            c["service"]["port"] = 1
            c["allowed_origins"].append("http://evil")
            c["features"].clear()
            self.assertEqual(load(name), want, name)

    def test_env_overrides_do_not_stick(self):
        load("prod.json", env={"SVC__DB__POOL__MAX": "3", "SVC__FEATURES__BETA": "true", "SVC__NEW__KEY": "x"})
        load("base.json", env={"SVC__DB__PORT": "1", "SVC__SERVICE__NAME": "zzz"})
        self.assertEqual(load("prod.json"), PROD)
        self.assertEqual(load("base.json"), BASE)


class MergeRules(TmpDirTest):
    def test_list_order_and_own_keys(self):
        self.write("a.json", {"v": "a", "w": "a", "only_a": 1, "sec": {"a": 1, "v": "a"}})
        self.write("b.json", {"v": "b", "sec": {"b": 2, "v": "b"}})
        x = self.write("x.json", {"extends": ["a.json", "b.json"], "w": "x"})
        self.assertEqual(load_config(x, env={}),
                         {"v": "b", "w": "x", "only_a": 1, "sec": {"a": 1, "b": 2, "v": "b"}})
        y = self.write("y.json", {"extends": ["b.json", "a.json"]})
        self.assertEqual(load_config(y, env={})["v"], "a")

    def test_deep_merge_nulls_and_replacements(self):
        self.write("base.json", {"s": {"a": 1, "deep": {"x": 1, "y": {"z": 1, "keep": True}}},
                                 "lst": [1, 2, 3], "db": {"host": "h"}, "region": "r", "gone": 5})
        child = self.write("sub/child.json", {
            "extends": "../base.json",
            "s": {"a": None, "b": 3, "deep": {"y": {"z": 2}}},
            "lst": [9],
            "db": "sqlite:///x.db",
            "region": {"primary": "eu"},
            "gone": None,
            "new": {"x": None, "y": 2, "inner": {"q": None}},
        })
        self.assertEqual(load_config(child, env={}), {
            "s": {"b": 3, "deep": {"x": 1, "y": {"z": 2, "keep": True}}},
            "lst": [9],
            "db": "sqlite:///x.db",
            "region": {"primary": "eu"},
            "new": {"y": 2, "inner": {}},
        })

    def test_extends_key_never_in_result(self):
        self.write("p.json", {"extends": [], "k": 1})
        c = self.write("c.json", {"extends": "p.json"})
        self.assertEqual(load_config(c, env={}), {"k": 1})


class EnvOverrides(unittest.TestCase):
    def test_booleans(self):
        for raw in ["true", "TRUE", "yes", "Yes", "1"]:
            self.assertIs(load("base.json", {"SVC__FEATURES__AUDIT": raw})["features"]["audit"], True, raw)
        for raw in ["false", "False", "no", "NO", "0"]:
            self.assertIs(load("base.json", {"SVC__FEATURES__BETA": raw})["features"]["beta"], False, raw)
        for raw in ["maybe", "2", "", "on"]:
            with self.assertRaises(ConfigError, msg=raw):
                load("base.json", {"SVC__FEATURES__BETA": raw})

    def test_numbers(self):
        c = load("base.json", {"SVC__DB__PORT": "6543", "SVC__DB__TIMEOUT": "3"})
        self.assertEqual(c["db"]["port"], 6543)
        self.assertIs(type(c["db"]["port"]), int)
        self.assertEqual(c["db"]["timeout"], 3.0)
        self.assertIs(type(c["db"]["timeout"]), float)
        for env in [{"SVC__DB__PORT": "54.3"}, {"SVC__DB__PORT": "true"}, {"SVC__DB__TIMEOUT": "slow"}]:
            with self.assertRaises(ConfigError, msg=str(env)):
                load("base.json", env)

    def test_strings_new_keys_and_prefix_case(self):
        c = load("prod.json", {"SVC__REGION": "ap-south-1", "SVC__CACHE__TTL": "60", "SVC__DB__SSLMODE": "require",
                               "svc__service__port": "9000", "Svc__Db__Pool__Max": "5",
                               "SVCX__REGION": "no", "MY_SVC__REGION": "no", "PATH": "/bin"})
        self.assertEqual(c["region"], "ap-south-1")
        self.assertEqual(c["cache"], {"ttl": "60"})
        self.assertEqual(c["db"]["sslmode"], "require")
        self.assertEqual(c["service"]["port"], 9000)
        self.assertEqual(c["db"]["pool"], {"min": 1, "max": 5})

    def test_errors(self):
        for env in [{"SVC__DB": "x"}, {"SVC__ALLOWED_ORIGINS": "x"}, {"SVC__REGION__ZONE": "a"}]:
            with self.assertRaises(ConfigError, msg=str(env)):
                load("base.json", env)

    def test_default_is_os_environ(self):
        with mock.patch.dict(os.environ, {"SVC__DB__PORT": "7000", "SVC__FEATURES__BETA": "no"}):
            c = load_config(os.path.join(CONFIGS, "base.json"))
        self.assertEqual(c["db"]["port"], 7000)
        self.assertIs(c["features"]["beta"], False)


class Cycles(TmpDirTest):
    def assertCycle(self, path, msg):
        with self.assertRaises(ConfigError) as cm:
            load_config(path, env={})
        self.assertEqual(str(cm.exception), msg)

    def test_two_files(self):
        app = self.write("app.json", {"extends": "base.json", "a": 1})
        self.write("base.json", {"extends": "app.json", "b": 1})
        self.assertCycle(app, "extends cycle: app.json -> base.json -> app.json")

    def test_self(self):
        self.assertCycle(self.write("self.json", {"extends": "self.json"}), "extends cycle: self.json -> self.json")

    def test_deeper_and_subdirs(self):
        a = self.write("a.json", {"extends": ["ok.json", "sub/b.json"]})
        self.write("ok.json", {"ok": 1})
        self.write("sub/b.json", {"extends": "c.json"})
        self.write("sub/c.json", {"extends": "../sub/b.json"})
        self.assertCycle(a, "extends cycle: a.json -> b.json -> c.json -> b.json")

    def test_diamond_is_not_a_cycle(self):
        self.write("common.json", {"c": 1, "shared": {"c": True}})
        self.write("left/l.json", {"extends": "../common.json", "l": 1, "shared": {"l": True}})
        self.write("right/r.json", {"extends": ["../common.json", "../common.json"], "r": 1})
        top = self.write("top.json", {"extends": ["left/l.json", "right/r.json"], "t": 1})
        c = load_config(top, env={})
        self.assertEqual((c["c"], c["l"], c["r"], c["t"]), (1, 1, 1, 1))
        self.assertTrue(c["shared"]["c"])


class Errors(TmpDirTest):
    def test_errors(self):
        cases = [
            self.write("m.json", {"extends": "missing.json"}),
            self.write("bad.json", "{not json"),
            self.write("list.json", "[1, 2]"),
            self.write("e.json", {"extends": 5}),
            self.write("p.json", {"extends": "bad.json"}),
        ]
        for path in cases:
            with self.assertRaises(ConfigError, msg=path):
                load_config(path, env={})


if __name__ == "__main__":
    unittest.main()
