import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout

from envmap import dumps, flatten, loads, unflatten
from envmap.__main__ import main

ROUND_TRIP = [
    {},
    {"a": 1},
    {"features": ["invoices", "refunds"]},
    {"debug": False, "on": True, "password": None},
    {"version": "2024", "t": "true", "n": "null", "f": "1.5", "neg": "-3", "e": "1e3"},
    {"q": '"quoted"', "l": "[1, 2]", "o": "{}", "lb": "[", "s": "hello world", "empty": ""},
    {"limits": {}, "tags": [], "db": {"opts": {}}},
    {"servers": ["s%d" % i for i in range(12)]},
    {"servers": [{"host": "h%d" % i, "port": 8000 + i} for i in range(11)]},
    {"matrix": [[1, 2], [3], [], [[4, 5]], ["x", None, True]]},
    {"mixed": [1, "two", 3.5, None, False, {"k": "v"}, [], {}]},
    {"unicode": "Grüße", "emoji_free": "naïve café", "ratio": 0.25, "big": 12345678901234567890},
    {"service": "billing", "debug": False, "db": {"host": "db1.internal", "port": 5432, "user": "billing",
     "password": None}, "features": ["invoices", "refunds"],
     "replicas": [{"host": "r1", "weight": 0.5}, {"host": "r2", "weight": 0.5}], "limits": {}, "version": "2024"},
    {"Deep": {"A1": {"b_2": {"C": [{"d": [0, {"e": "f"}]}]}}}},
]


class HiddenEncoding(unittest.TestCase):
    def test_exact_flatten(self):
        cfg = {"debug": True, "level": None, "port": "8080", "name": "web", "ratio": 0.5, "n": 3,
               "tags": ["a", 7, False], "empty": {}, "none": [], "quoted": '"x"', "word": "true"}
        self.assertEqual(flatten(cfg, prefix="APP"), {
            "APP__debug": "true", "APP__level": "null", "APP__port": '"8080"', "APP__name": "web",
            "APP__ratio": "0.5", "APP__n": "3", "APP__tags__0": "a", "APP__tags__1": "7", "APP__tags__2": "false",
            "APP__empty": "{}", "APP__none": "[]", "APP__quoted": '"\\"x\\""', "APP__word": '"true"'})

    def test_top_level_empty(self):
        self.assertEqual(flatten({}, prefix="X"), {})
        self.assertEqual(unflatten({}, prefix="X"), {})

    def test_nested_list_names(self):
        self.assertEqual(flatten({"m": [[1], ["a"]]}, prefix="P"), {"P__m__0__0": "1", "P__m__1__0": "a"})


class HiddenRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        for cfg in ROUND_TRIP:
            for prefix in ["APP", "svc_v2"]:
                env = flatten(cfg, prefix)
                self.assertTrue(all(isinstance(v, str) for v in env.values()), cfg)
                self.assertEqual(unflatten(env, prefix), cfg)
                self.assertEqual(unflatten(loads(dumps(env)), prefix), cfg)

    def test_types_preserved(self):
        back = unflatten(flatten({"a": "1", "b": 1, "c": 1.0, "d": False, "e": "False"}))
        self.assertEqual([type(back[k]) for k in "abcde"], [str, int, float, bool, str])
        self.assertEqual(back["e"], "False")


class HiddenUnflatten(unittest.TestCase):
    def test_prefix_filter(self):
        env = {"APP__a": "1", "APPLE__x": "2", "APP_V2__y": "3", "APP": "4", "OTHER": "5", "app__b": "6"}
        self.assertEqual(unflatten(env, prefix="APP"), {"a": 1})

    def test_list_order(self):
        env = {"APP__l__%d" % i: "v%d" % i for i in range(12)}
        self.assertEqual(unflatten(env), {"l": ["v%d" % i for i in range(12)]})

    def test_index_gap_rejected(self):
        with self.assertRaises(ValueError):
            unflatten({"APP__l__0": "a", "APP__l__2": "b"})
        with self.assertRaises(ValueError):
            unflatten({"APP__l__1": "a"})

    def test_decoding(self):
        env = {"APP__a": "true", "APP__b": "null", "APP__c": '"5"', "APP__d": "plain text", "APP__e": "{}",
               "APP__f": "[]", "APP__g": "-0.5"}
        self.assertEqual(unflatten(env), {"a": True, "b": None, "c": "5", "d": "plain text", "e": {}, "f": [],
                                          "g": -0.5})


class HiddenCli(unittest.TestCase):
    def test_check_example(self):
        here = os.getcwd()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["check", os.path.join(here, "examples", "config.json")])
        self.assertEqual((rc, buf.getvalue()), (0, "ok\n"))

    def test_cli_round_trip(self):
        d = tempfile.mkdtemp()
        try:
            cfg = ROUND_TRIP[-2]
            src = os.path.join(d, "c.json")
            with open(src, "w") as f:
                json.dump(cfg, f)
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["flatten", src, "--prefix", "SVC"]), 0)
            envf = os.path.join(d, "c.env")
            with open(envf, "w") as f:
                f.write(buf.getvalue())
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(main(["unflatten", envf, "--prefix", "SVC"]), 0)
            self.assertEqual(json.loads(buf.getvalue()), cfg)
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
