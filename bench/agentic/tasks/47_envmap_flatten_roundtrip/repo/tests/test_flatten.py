import unittest

from envmap import flatten, unflatten


class FlattenTests(unittest.TestCase):
    def test_nested_dicts(self):
        cfg = {"db": {"host": "db1", "port": 5432}, "name": "web"}
        env = flatten(cfg, prefix="APP")
        self.assertEqual(env, {"APP__db__host": "db1", "APP__db__port": "5432", "APP__name": "web"})
        self.assertEqual(unflatten(env, prefix="APP"), cfg)

    def test_list_of_dicts(self):
        cfg = {"replicas": [{"host": "r1"}, {"host": "r2"}]}
        env = flatten(cfg, prefix="SVC")
        self.assertEqual(env, {"SVC__replicas__0__host": "r1", "SVC__replicas__1__host": "r2"})
        self.assertEqual(unflatten(env, prefix="SVC"), cfg)

    def test_bad_key(self):
        with self.assertRaises(ValueError):
            flatten({"bad-key": 1})
        with self.assertRaises(ValueError):
            flatten({"a__b": 1})

    def test_conflict(self):
        with self.assertRaises(ValueError):
            unflatten({"APP__db": "1", "APP__db__host": "x"})


if __name__ == "__main__":
    unittest.main()
