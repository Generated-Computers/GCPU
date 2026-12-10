import io
import json
import os
import subprocess
import sys
import unittest
import warnings

from pagerkit import Client, FakeTransport
from pagerkit.export import export_csv
from pagerkit.stats import count_by, top_values
from pagerkit.sync import sync_resource

HERE = os.path.dirname(os.path.abspath(__file__))
THIS_FILE = os.path.abspath(__file__)
MSG_METHOD = "Client.fetch_all() is deprecated; use Client.list_items() instead"
MSG_ARG = "the 'page_size' argument is deprecated; use 'batch_size' instead"


def make():
    data = {"users": [{"id": i, "name": "u%d" % i, "team": "abc"[i % 3]} for i in range(1, 12)]}
    transport = FakeTransport(data)
    return Client(transport), transport


def deprecations(caught):
    return [w for w in caught if issubclass(w.category, DeprecationWarning)]


class Recorder:
    def __enter__(self):
        self.cm = warnings.catch_warnings(record=True)
        self.caught = self.cm.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        return self.cm.__exit__(*exc)

    @property
    def deps(self):
        return deprecations(self.caught)


class ListItems(unittest.TestCase):
    def test_default_batch_size(self):
        client, t = make()
        with Recorder() as r:
            items = client.list_items("users")
        self.assertEqual([x["id"] for x in items], list(range(1, 12)))
        self.assertEqual(t.calls, [("users", 0, 50)])
        self.assertEqual(r.deps, [])

    def test_positional_and_keyword(self):
        client, t = make()
        with Recorder() as r:
            self.assertEqual(len(client.list_items("users", 4)), 11)
            self.assertEqual([c[2] for c in t.calls], [4, 4, 4])
            t.calls.clear()
            self.assertEqual([x["id"] for x in client.list_items("users", batch_size=2, filters={"team": "a"})],
                             [3, 6, 9])
            self.assertEqual({c[2] for c in t.calls}, {2})
            self.assertEqual([x["id"] for x in client.list_items("users", 5, {"team": "b"})], [1, 4, 7, 10])
        self.assertEqual(r.deps, [])

    def test_invalid_batch_size(self):
        client, _ = make()
        for bad in (0, 101):
            with self.assertRaises(ValueError):
                client.list_items("users", batch_size=bad)

    def test_page_size_alias(self):
        client, t = make()
        with Recorder() as r:
            items = client.list_items("users", page_size=3)
        self.assertEqual(len(items), 11)
        self.assertEqual({c[2] for c in t.calls}, {3})
        self.assertEqual(len(r.deps), 1, [str(w.message) for w in r.caught])
        self.assertEqual(str(r.deps[0].message), MSG_ARG)
        self.assertEqual(os.path.abspath(r.deps[0].filename), THIS_FILE, "warning does not point at the caller")

    def test_both_names(self):
        client, _ = make()
        with Recorder():
            with self.assertRaises(TypeError):
                client.list_items("users", batch_size=2, page_size=2)
            with self.assertRaises(TypeError):
                client.list_items("users", 2, page_size=2)


class FetchAll(unittest.TestCase):
    def check_one_warning(self, r):
        self.assertEqual(len(r.deps), 1, [str(w.message) for w in r.caught])
        self.assertEqual(str(r.deps[0].message), MSG_METHOD)
        self.assertEqual(os.path.abspath(r.deps[0].filename), THIS_FILE, "warning does not point at the caller")

    def test_default(self):
        client, t = make()
        with Recorder() as r:
            items = client.fetch_all("users")
        self.check_one_warning(r)
        self.assertEqual(items, make()[0].list_items("users"))
        self.assertEqual(t.calls, [("users", 0, 50)])

    def test_page_size_keyword(self):
        client, t = make()
        with Recorder() as r:
            items = client.fetch_all("users", page_size=4)
        self.check_one_warning(r)
        self.assertEqual(len(items), 11)
        self.assertEqual([c[2] for c in t.calls], [4, 4, 4])

    def test_positional(self):
        client, t = make()
        with Recorder() as r:
            items = client.fetch_all("users", 2, {"team": "c"})
        self.check_one_warning(r)
        self.assertEqual([x["id"] for x in items], [2, 5, 8, 11])
        self.assertEqual({c[2] for c in t.calls}, {2})


class Callers(unittest.TestCase):
    def test_package_uses_new_api(self):
        client, t = make()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            store = {}
            self.assertEqual(sync_resource(client, "users", store, batch_size=5),
                             {"added": 11, "updated": 0, "removed": 0})
            self.assertEqual({c[2] for c in t.calls}, {5})
            t.calls.clear()
            self.assertEqual(sync_resource(client, "users", store, 6), {"added": 0, "updated": 0, "removed": 0})
            self.assertEqual({c[2] for c in t.calls}, {6})
            t.calls.clear()
            out = io.StringIO()
            self.assertEqual(export_csv(client, "users", ["id", "team"], out, batch_size=4, filters={"team": "a"}), 3)
            self.assertEqual(out.getvalue(), "id,team\n3,a\n6,a\n9,a\n")
            self.assertEqual({c[2] for c in t.calls}, {4})
            self.assertEqual(count_by(client, "users", "team"), {"a": 3, "b": 4, "c": 4})
            self.assertEqual(top_values(client, "users", "team", 1), [("b", 4)])
            self.assertEqual(client.get("users", 7)["name"], "u7")
            self.assertEqual(client.count("users", {"team": "c"}), 4)

    def run_py(self, *args):
        return subprocess.run([sys.executable, "-W", "error::DeprecationWarning"] + list(args),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def test_cli(self):
        r = self.run_py("-m", "pagerkit", "--data", "data/demo.json", "list", "users", "--batch-size", "2",
                        "--filter", "team=web")
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-500:])
        with open("data/demo.json") as f:
            users = [u for u in json.load(f)["users"] if u["team"] == "web"]
        self.assertEqual(r.stdout.decode(), "".join(json.dumps(u, sort_keys=True) + "\n" for u in users))
        r = self.run_py("-m", "pagerkit", "--data", "data/demo.json", "export", "orders", "--fields", "id,total",
                        "--batch-size", "3")
        self.assertEqual(r.returncode, 0, r.stderr.decode()[-500:])
        self.assertEqual(r.stdout.decode().splitlines()[:2], ["id,total", "100,9.5"])
        r = self.run_py("-m", "pagerkit", "--data", "data/demo.json", "list", "users", "--page-size", "2")
        self.assertEqual(r.returncode, 2, "--page-size should no longer be accepted")

    def test_examples(self):
        for name in ("list_users", "export_orders"):
            r = self.run_py(os.path.join("examples", name + ".py"))
            self.assertEqual(r.returncode, 0, "%s: %s" % (name, r.stderr.decode()[-500:]))
            with open(os.path.join(HERE, name + ".out")) as f:
                self.assertEqual(r.stdout.decode(), f.read(), name)


if __name__ == "__main__":
    unittest.main()
