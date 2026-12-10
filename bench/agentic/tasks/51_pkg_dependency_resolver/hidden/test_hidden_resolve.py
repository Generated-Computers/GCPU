import io
import os
import random
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout

from pkgres import Index, RequirementError, ResolutionError, load_index, parse_requirement
from pkgres.resolver import resolve

import pkgres

INDEX = os.path.join(os.getcwd(), "data", "index.json")


def check_valid(test, index, reqs, result):
    """The result satisfies every requirement and contains exactly the packages that are required."""
    needed = set()
    todo = [parse_requirement(r) for r in reqs]
    for name, version in result.items():
        test.assertIn(name, index)
        test.assertIn(version, index.versions(name))
        todo.extend(index.requires(name, version))
    for r in todo:
        test.assertIn(r.name, result, "required package %s missing from %r" % (r.name, result))
        test.assertTrue(r.constraint.allows(result[r.name]), "%s violates %s" % (result[r.name], r.text))
        needed.add(r.name)
    test.assertEqual(set(result), needed, "extra packages in result")


def oracle(index, reqs):
    """The documented search, written as an explicit stack-free recursion over constraint lists."""
    parsed = [parse_requirement(r) for r in reqs]
    for r in parsed:
        if r.name not in index:
            raise ResolutionError("unknown package %r" % r.name)

    def search(chosen):
        cons = {}
        for r in parsed:
            cons.setdefault(r.name, []).append(r.constraint)
        for n, v in chosen.items():
            for d in index.requires(n, v):
                cons.setdefault(d.name, []).append(d.constraint)
        for n, v in chosen.items():
            if not all(c.allows(v) for c in cons.get(n, [])):
                return None
        open_ = sorted(n for n in cons if n not in chosen)
        if not open_:
            return dict(chosen)
        n = open_[0]
        for v in (index.versions(n) if n in index else []):
            if all(c.allows(v) for c in cons[n]):
                chosen[n] = v
                got = search(chosen)
                del chosen[n]
                if got is not None:
                    return got
        return None

    got = search({})
    if got is None:
        raise ResolutionError("no solution for: " + ", ".join(r.text for r in parsed))
    return got


class ResolveTests(unittest.TestCase):
    def setUp(self):
        self.idx = load_index(INDEX)

    def test_exported(self):
        self.assertIs(pkgres.resolve, resolve)

    def test_highest_versions(self):
        got = resolve(self.idx, ["web"])
        self.assertEqual(got, {"crypto": "2.0.0", "http": "2.1.0", "log": "1.3.0", "markup": "3.1.0",
                               "tls": "1.2.0", "tmpl": "2.0.0", "web": "3.0.0"})
        check_valid(self, self.idx, ["web"], got)

    def test_constraints_from_requirements(self):
        got = resolve(self.idx, ["web", "http<2"])
        self.assertEqual(got, {"crypto": "2.0.0", "http": "1.6.2", "log": "1.3.0", "markup": "2.9.0",
                               "tls": "1.2.0", "tmpl": "1.4.0", "web": "2.4.1"})
        got = resolve(self.idx, ["web>=3", "log<1.2"])
        self.assertEqual(got["http"], "2.0.0")
        self.assertEqual(got["log"], "1.0.0")
        self.assertEqual(resolve(self.idx, ["log>=1", "log<1.3", "log!=1.2"]), {"log": "1.0.0"})

    def test_backtracks_into_earlier_choice(self):
        idx = Index({
            "a": {"2.0": ["c<1.0"], "1.0": ["c"]},
            "b": {"1.0": ["c>=1.0"]},
            "c": {"0.5": [], "1.0": [], "2.0": []},
        })
        self.assertEqual(resolve(idx, ["a", "b"]), {"a": "1.0", "b": "1.0", "c": "2.0"})

    def test_alphabetical_decision_order(self):
        idx = Index({
            "a": {"2.0": ["c<2"], "1.0": []},
            "b": {"2.0": ["c>=2"], "1.0": []},
            "c": {"1.0": [], "2.0": []},
        })
        self.assertEqual(resolve(idx, ["b", "a"]), {"a": "2.0", "b": "1.0", "c": "1.0"})
        self.assertEqual(resolve(idx, ["a", "b"]), {"a": "2.0", "b": "1.0", "c": "1.0"})

    def test_newly_required_package_decided_in_alphabetical_order(self):
        idx = Index({
            "m": {"1.0": ["d"]},
            "x": {"2.0": ["d<2"], "1.0": []},
            "d": {"1.0": [], "2.0": []},
        })
        self.assertEqual(resolve(idx, ["m", "x"]), {"d": "2.0", "m": "1.0", "x": "1.0"})

    def test_abandoned_choice_is_fully_undone(self):
        idx = Index({
            "a": {"2.0": ["b>=2", "c<2", "zz"], "1.0": ["b"]},
            "b": {"2.0": [], "1.0": []},
            "c": {"1.0": [], "3.0": []},
        })
        self.assertEqual(resolve(idx, ["a"]), {"a": "1.0", "b": "2.0"})
        self.assertEqual(resolve(idx, ["a", "c"]), {"a": "1.0", "b": "2.0", "c": "3.0"})

    def test_deep_backtracking(self):
        idx = Index({
            "app": {"3": ["lib>=2"], "2": ["lib>=1,<3"], "1": ["lib"]},
            "lib": {"3": ["core>=3"], "2": ["core>=2"], "1": ["core"]},
            "core": {"3": ["zz"], "2": [], "1": []},
            "plugin": {"1": ["core<2"]},
        })
        self.assertEqual(resolve(idx, ["app"]), {"app": "3", "core": "2", "lib": "2"})
        self.assertEqual(resolve(idx, ["app", "plugin"]), {"app": "2", "core": "1", "lib": "1", "plugin": "1"})

    def test_dependency_on_chosen_version_checked(self):
        idx = Index({
            "a": {"1": []},
            "b": {"2": ["a>=2"], "1": ["a"]},
        })
        self.assertEqual(resolve(idx, ["a", "b"]), {"a": "1", "b": "1"})

    def test_errors(self):
        with self.assertRaises(ResolutionError) as cm:
            resolve(self.idx, ["web", "nope>=1"])
        self.assertEqual(str(cm.exception), "unknown package 'nope'")
        with self.assertRaises(ResolutionError) as cm:
            resolve(self.idx, ["web>=3", "tmpl<1.3"])
        self.assertEqual(str(cm.exception), "no solution for: web>=3, tmpl<1.3")
        with self.assertRaises(ResolutionError) as cm:
            resolve(self.idx, ["admin"])
        self.assertEqual(str(cm.exception), "no solution for: admin")
        with self.assertRaises(RequirementError):
            resolve(self.idx, ["Web"])

    def test_random_indexes_match_documented_search(self):
        names = ["a", "b", "c", "d", "e", "f", "g"]
        vers = ["1.0", "1.1", "2.0", "2.5", "3.0"]
        rng = random.Random(4242)
        solved = failed = 0
        for case in range(120):
            data = {}
            for n in names:
                data[n] = {}
                for v in rng.sample(vers, rng.randint(1, 4)):
                    deps = []
                    for d in rng.sample([x for x in names if x != n] + ["zz"], rng.randint(0, 3)):
                        if d == "zz" and rng.random() < 0.7:
                            continue
                        kind = rng.randint(0, 4)
                        x, y = sorted(rng.sample(vers, 2), key=lambda s: tuple(map(float, s.split("."))))
                        deps.append(d + ["", ">=" + x, "<" + y, "!=" + x, ">=%s,<%s" % (x, y)][kind])
                    data[n][v] = deps
            idx = Index(data)
            reqs = [n + rng.choice(["", "", ">=1.1", "<3", "!=2.0"]) for n in rng.sample(names, rng.randint(1, 3))]
            try:
                want = oracle(idx, reqs)
            except ResolutionError as e:
                with self.assertRaises(ResolutionError, msg="case %d %r" % (case, reqs)) as cm:
                    resolve(idx, reqs)
                self.assertEqual(str(cm.exception), str(e))
                failed += 1
                continue
            got = resolve(idx, reqs)
            self.assertEqual(got, want, "case %d %r %r" % (case, reqs, data))
            check_valid(self, idx, reqs, got)
            solved += 1
        self.assertGreater(solved, 20)
        self.assertGreater(failed, 5)


class ResolveCliTests(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        from pkgres.cli import main
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(["--index", INDEX] + list(argv))
        return rc, out.getvalue(), err.getvalue()

    def test_resolve_output(self):
        self.assertEqual(self.run_cli("resolve", "cli", "log<1.3"), (0, "cli==1.0.0\nlog==1.2.0\n", ""))
        rc, out, err = self.run_cli("resolve", "web<3")
        self.assertEqual(out, "crypto==2.0.0\nhttp==2.1.0\nlog==1.3.0\nmarkup==2.9.0\ntls==1.2.0\n"
                              "tmpl==1.4.0\nweb==2.4.1\n")

    def test_resolve_errors(self):
        self.assertEqual(self.run_cli("resolve", "admin"), (1, "", "error: no solution for: admin\n"))
        self.assertEqual(self.run_cli("resolve", "web", "nope"), (1, "", "error: unknown package 'nope'\n"))
        rc, out, err = self.run_cli("resolve", "web>>2")
        self.assertEqual(rc, 2)
        self.assertTrue(err.startswith("error: "))

    def test_module_entry(self):
        r = subprocess.run([sys.executable, "-m", "pkgres", "resolve", "cli"], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        self.assertEqual((r.returncode, r.stdout), (0, "cli==1.0.0\nlog==1.3.0\n"))


if __name__ == "__main__":
    unittest.main()
