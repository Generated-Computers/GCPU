import copy
import random
import unittest

from cfgstore import CachedStore, Store

BASE = {"db": {"host": "localhost", "port": 5432, "pool": {"size": 5}},
        "dbx": {"host": "replica"}, "log": {"level": "info"}}


def make():
    return CachedStore(Store(copy.deepcopy(BASE)))


class HiddenSymptoms(unittest.TestCase):
    def test_set_child_invalidates_ancestor_sections(self):
        s = make()
        s.section("db")
        s.section("")
        s.get("db")
        s.set("db.port", 5433)
        self.assertEqual(s.section("db")["port"], 5433)
        self.assertEqual(s.section("")["db"]["port"], 5433)
        self.assertEqual(s.get("db")["port"], 5433)

    def test_set_deep_child_invalidates_all_ancestors(self):
        s = make()
        s.section("db.pool")
        s.section("db")
        s.set("db.pool.size", 9)
        self.assertEqual(s.section("db.pool"), {"size": 9})
        self.assertEqual(s.section("db")["pool"], {"size": 9})

    def test_set_parent_invalidates_descendants(self):
        s = make()
        self.assertEqual(s.get("db.host"), "localhost")
        s.section("db.pool")
        s.set("db", {"host": "db1"})
        self.assertEqual(s.get("db.host"), "db1")
        with self.assertRaises(KeyError):
            s.get("db.port")
        with self.assertRaises(KeyError):
            s.section("db.pool")

    def test_delete_invalidates(self):
        s = make()
        self.assertEqual(s.get("db.port"), 5432)
        s.section("db")
        s.delete("db.port")
        with self.assertRaises(KeyError):
            s.get("db.port")
        self.assertEqual(s.get("db.port", 1), 1)
        self.assertNotIn("port", s.section("db"))

    def test_delete_section_invalidates_descendants(self):
        s = make()
        s.get("db.pool.size")
        s.delete("db")
        with self.assertRaises(KeyError):
            s.get("db.pool.size")
        self.assertNotIn("db", s.section(""))


class HiddenCopies(unittest.TestCase):
    def test_section_result_is_independent(self):
        s = make()
        d = s.section("db")
        d["port"] = 1
        d["pool"]["size"] = 99
        self.assertEqual(s.section("db")["port"], 5432)
        self.assertEqual(s.section("db")["pool"]["size"], 5)
        self.assertEqual(s.get("db.pool.size"), 5)

    def test_get_result_is_independent(self):
        s = make()
        v = s.get("db.pool")
        v["size"] = 77
        self.assertEqual(s.get("db.pool"), {"size": 5})
        v2 = s.get("db.pool")
        v2["extra"] = 1
        self.assertEqual(s.get("db.pool"), {"size": 5})

    def test_set_stores_copy(self):
        s = make()
        val = {"host": "db1", "opts": {"ssl": True}}
        s.set("db", val)
        val["host"] = "evil"
        val["opts"]["ssl"] = False
        self.assertEqual(s.get("db.host"), "db1")
        self.assertEqual(s.section("db"), {"host": "db1", "opts": {"ssl": True}})

    def test_plain_store_set_copies(self):
        st = Store({})
        val = {"a": [1, 2]}
        st.set("x", val)
        val["a"].append(3)
        self.assertEqual(st.get("x"), {"a": [1, 2]})


class HiddenTargeted(unittest.TestCase):
    def test_unrelated_write_keeps_cache(self):
        s = make()
        s.section("db")
        s.get("db.host")
        h = s.hits
        s.set("log.level", "debug")
        s.section("db")
        s.get("db.host")
        self.assertEqual(s.hits, h + 2)

    def test_sibling_prefix_not_invalidated(self):
        s = make()
        self.assertEqual(s.get("dbx.host"), "replica")
        s.section("dbx")
        h = s.hits
        s.set("db", {"host": "db1"})
        s.delete("db.host")
        self.assertEqual(s.get("dbx.host"), "replica")
        self.assertEqual(s.section("dbx"), {"host": "replica"})
        self.assertEqual(s.hits, h + 2)

    def test_sibling_key_not_invalidated(self):
        s = make()
        s.get("db.host")
        h = s.hits
        s.set("db.port", 1)
        self.assertEqual(s.get("db.host"), "localhost")
        self.assertEqual(s.hits, h + 1)

    def test_repeated_reads_after_write_hit_again(self):
        s = make()
        s.set("db.port", 1)
        s.section("db")
        h = s.hits
        s.section("db")
        self.assertEqual(s.hits, h + 1)


PATHS = ["", "db", "db.host", "db.port", "db.pool", "db.pool.size", "dbx", "dbx.host", "log", "log.level",
         "log.level.x"]
VALUES = [1, "a", None, {"size": 3}, {"host": "h", "pool": {"size": 1}}, [1, 2], {}]


def call(obj, op, args):
    try:
        return ("ok", getattr(obj, op)(*args))
    except Exception as e:  # noqa
        return ("exc", type(e).__name__)


class HiddenDifferential(unittest.TestCase):
    def test_random_sequences(self):
        for seed in range(40):
            rnd = random.Random(seed)
            plain = Store(copy.deepcopy(BASE))
            cached = CachedStore(Store(copy.deepcopy(BASE)))
            for step in range(120):
                op = rnd.choice(["get", "get", "section", "section", "set", "delete", "getd"])
                path = rnd.choice(PATHS)
                if op == "set":
                    v = copy.deepcopy(rnd.choice(VALUES))
                    v2 = copy.deepcopy(v)
                    r1, r2 = call(plain, "set", (path, v)), call(cached, "set", (path, v2))
                    if isinstance(v2, dict):
                        v2["mut"] = step
                    if isinstance(v, dict):
                        v["mut"] = step
                elif op == "getd":
                    r1, r2 = call(plain, "get", (path, "D")), call(cached, "get", (path, "D"))
                else:
                    args = (path,)
                    r1, r2 = call(plain, op, args), call(cached, op, args)
                self.assertEqual(r1, r2, "seed %d step %d: %s(%r)" % (seed, step, op, path))
                res = r2[1]
                if isinstance(res, dict):
                    res["mut"] = step
                    for k in list(res):
                        if isinstance(res[k], dict):
                            res[k]["mut2"] = step
                elif isinstance(res, list):
                    res.append(step)
            self.assertEqual(plain.to_dict(), cached.to_dict(), "seed %d" % seed)


if __name__ == "__main__":
    unittest.main()
