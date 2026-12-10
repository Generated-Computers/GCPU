import unittest

from layered import apply_env, deep_merge


class TestDeepMerge(unittest.TestCase):
    def test_nested(self):
        base = {"a": 1, "b": {"x": 1, "y": 2}, "l": [1, 2]}
        got = deep_merge(base, {"b": {"y": 3, "z": 4}, "l": [9]})
        self.assertEqual(got, {"a": 1, "b": {"x": 1, "y": 3, "z": 4}, "l": [9]})

    def test_inputs_unchanged(self):
        base = {"b": {"x": 1}}
        over = {"b": {"x": 2}}
        deep_merge(base, over)
        self.assertEqual(base, {"b": {"x": 1}})
        self.assertEqual(over, {"b": {"x": 2}})

    def test_scalar_replaces_dict(self):
        self.assertEqual(deep_merge({"a": {"x": 1}}, {"a": None}), {"a": None})


class TestApplyEnv(unittest.TestCase):
    def test_types(self):
        cfg = {"db": {"host": "h", "port": 1}, "ratio": 0.5, "hosts": ["a"]}
        env = {"APP_DB__HOST": "db2", "APP_DB__PORT": "5433", "APP_RATIO": "0.25",
               "APP_HOSTS": "x, y", "OTHER": "1", "APP_UNKNOWN": "z"}
        apply_env(cfg, env)
        self.assertEqual(cfg, {"db": {"host": "db2", "port": 5433}, "ratio": 0.25, "hosts": ["x", "y"]})

    def test_bool_true(self):
        cfg = {"debug": False}
        apply_env(cfg, {"APP_DEBUG": "true"})
        self.assertIs(cfg["debug"], True)


if __name__ == "__main__":
    unittest.main()
