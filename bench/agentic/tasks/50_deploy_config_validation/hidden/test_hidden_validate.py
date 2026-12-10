import copy
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from deployer.cli import main
from deployer.validate import validate

GOOD = {"name": "web", "region": "eu-west", "image": {"repo": "r", "tag": "1"},
        "servers": [{"host": "a", "port": 80}]}

BROKEN_ERRORS = [
    "debug: expected bool, got string",
    "env.WORKERS: expected string, got int",
    "healthcheck.interval: must be >= 1",
    "healthcheck.timeout: must be <= 60",
    "image.tag: missing required key",
    "owner: unknown key",
    "region: must be one of eu-west, us-east, ap-south",
    "replicas: must be between 1 and 50",
    "servers[1].port: expected int, got string",
    "servers[1].weight: must be between 0 and 1",
    "servers[2].host: missing required key",
    "servers[2].port: must be between 1 and 65535",
    "servers[2].zone: unknown key",
    "strategy: must be one of rolling, recreate, blue-green",
]


def with_(**kw):
    cfg = copy.deepcopy(GOOD)
    cfg.update(kw)
    return cfg


class HiddenValidate(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate(GOOD), [])
        full = with_(replicas=50, strategy="blue-green", env={"A": "1"}, debug=True,
                     healthcheck={"path": "/h", "interval": 1, "timeout": 60.0},
                     servers=[{"host": "a", "port": 1, "weight": 0}, {"host": "b", "port": 65535, "weight": 1.0}])
        self.assertEqual(validate(full), [])

    def test_broken_example(self):
        with open(os.path.join("examples", "broken.json")) as f:
            self.assertEqual(validate(json.load(f)), BROKEN_ERRORS)

    def test_not_object(self):
        self.assertEqual(validate([1, 2]), ["config: expected object, got list"])
        self.assertEqual(validate(None), ["config: expected object, got null"])
        self.assertEqual(validate("x"), ["config: expected object, got string"])

    def test_missing_everything(self):
        self.assertEqual(validate({}), ["image: missing required key", "name: missing required key",
                                        "region: missing required key", "servers: missing required key"])

    def test_type_names(self):
        cases = [
            (with_(replicas=True), "replicas: expected int, got bool"),
            (with_(replicas=2.0), "replicas: expected int, got number"),
            (with_(replicas=None), "replicas: expected int, got null"),
            (with_(name=["a"]), "name: expected string, got list"),
            (with_(image="r:1"), "image: expected object, got string"),
            (with_(env=["A=1"]), "env: expected map, got list"),
            (with_(servers={"host": "a"}), "servers: expected list, got object"),
            (with_(debug=0), "debug: expected bool, got int"),
            (with_(healthcheck={"timeout": False}), "healthcheck.timeout: expected number, got bool"),
            (with_(servers=[{"host": "a", "port": 80, "weight": "0.5"}]),
             "servers[0].weight: expected number, got string"),
            (with_(servers=["a:80"]), "servers[0]: expected object, got string"),
        ]
        for cfg, err in cases:
            self.assertEqual(validate(cfg), [err])

    def test_number_accepts_int(self):
        self.assertEqual(validate(with_(healthcheck={"timeout": 30})), [])
        self.assertEqual(validate(with_(servers=[{"host": "a", "port": 80, "weight": 1}])), [])

    def test_wrong_type_not_checked_further(self):
        self.assertEqual(validate(with_(region=5)), ["region: expected string, got int"])
        self.assertEqual(validate(with_(image=[{"x": 1}])), ["image: expected object, got list"])

    def test_bounds(self):
        self.assertEqual(validate(with_(replicas=51)), ["replicas: must be between 1 and 50"])
        self.assertEqual(validate(with_(healthcheck={"timeout": 60.5})), ["healthcheck.timeout: must be <= 60"])
        self.assertEqual(validate(with_(healthcheck={"interval": -3})), ["healthcheck.interval: must be >= 1"])
        self.assertEqual(validate(with_(servers=[{"host": "a", "port": 0, "weight": -0.1}])),
                         ["servers[0].port: must be between 1 and 65535", "servers[0].weight: must be between 0 and 1"])

    def test_sorted_plain_string(self):
        servers = [{"host": "h%d" % i, "port": 80} for i in range(12)]
        servers[2]["port"] = 0
        servers[10]["port"] = "80"
        servers[11]["extra"] = 1
        errs = validate(with_(servers=servers, zz=1, aa=2))
        self.assertEqual(errs, ["aa: unknown key", "servers[10].port: expected int, got string",
                                "servers[11].extra: unknown key", "servers[2].port: must be between 1 and 65535",
                                "zz: unknown key"])

    def test_map_values(self):
        self.assertEqual(validate(with_(env={"B": 1, "A": None, "C": "ok"})),
                         ["env.A: expected string, got null", "env.B: expected string, got int"])


class CliCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.cwd = os.getcwd()
        shutil.copy(os.path.join("examples", "broken.json"), os.path.join(self.dir, "broken.json"))
        shutil.copy(os.path.join("examples", "web.json"), os.path.join(self.dir, "web.json"))
        os.chdir(self.dir)

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.dir)

    def write(self, name, obj=None, text=None):
        with open(name, "w") as f:
            f.write(text if text is not None else json.dumps(obj))

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                rc = main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()


class HiddenCli(CliCase):
    def test_check_ok(self):
        self.assertEqual(self.run_cli("check", "web.json"), (0, "web.json: OK\n", ""))
        self.assertEqual(self.run_cli("check", "./web.json"), (0, "./web.json: OK\n", ""))

    def test_check_errors(self):
        rc, out, err = self.run_cli("check", "broken.json")
        self.assertEqual((rc, err), (1, ""))
        self.assertEqual(out, "".join(e + "\n" for e in BROKEN_ERRORS) + "found 14 errors\n")

    def test_check_one_error(self):
        self.write("one.json", with_(replicas=0))
        self.assertEqual(self.run_cli("check", "one.json"),
                         (1, "replicas: must be between 1 and 50\nfound 1 error\n", ""))

    def test_plan_refuses_invalid(self):
        rc, out, err = self.run_cli("plan", "broken.json")
        self.assertEqual((rc, err), (1, ""))
        self.assertEqual(out, "".join(e + "\n" for e in BROKEN_ERRORS) + "found 14 errors\n")

    def test_plan_refuses_bad_types(self):
        self.write("hc.json", with_(healthcheck="/health"))
        self.assertEqual(self.run_cli("plan", "hc.json"),
                         (1, "healthcheck: expected object, got string\nfound 1 error\n", ""))
        self.write("list.json", [GOOD])
        self.assertEqual(self.run_cli("plan", "list.json"), (1, "config: expected object, got list\nfound 1 error\n", ""))

    def test_plan_valid(self):
        rc, out, err = self.run_cli("plan", "web.json")
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(out.splitlines()[0], "deploy registry.local/web:1.4.2 as web to eu-west (rolling, 3 replicas)")

    def test_missing_file(self):
        for cmd in ("check", "plan"):
            self.assertEqual(self.run_cli(cmd, "nope.json"), (2, "", "error: nope.json: file not found\n"))

    def test_invalid_json(self):
        self.write("bad.json", text='{\n  "name": "x",\n  "region" "eu-west"\n}\n')
        for cmd in ("check", "plan"):
            self.assertEqual(self.run_cli(cmd, "bad.json"),
                             (2, "", "error: bad.json: invalid JSON at line 3 column 12\n"))


if __name__ == "__main__":
    unittest.main()
