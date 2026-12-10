import os
import subprocess
import sys
import unittest

from buildorder import CycleError, DepGraph, load_manifest, parse_manifest

WS = os.getcwd()
SERVICES = os.path.join(WS, "examples", "services.txt")


class HiddenOrder(unittest.TestCase):
    def assertValidOrder(self, graph, order, expected_modules):
        self.assertEqual(len(order), len(set(order)), order)
        self.assertEqual(set(order), set(expected_modules))
        pos = {m: i for i, m in enumerate(order)}
        for m in order:
            for dep in graph.dependencies(m):
                self.assertIn(dep, pos, (m, dep, order))
                self.assertLess(pos[dep], pos[m], (m, dep, order))

    def test_services_example(self):
        g = load_manifest(SERVICES)
        self.assertValidOrder(g, g.build_order(), ["gateway", "auth", "billing", "db", "common"])

    def test_targets_with_shared_deps(self):
        g = load_manifest(SERVICES)
        self.assertValidOrder(g, g.build_order(["billing"]), ["billing", "db", "common"])
        self.assertValidOrder(g, g.build_order(["auth", "billing"]), ["auth", "billing", "db", "common"])
        self.assertValidOrder(g, g.build_order(["db", "gateway"]), ["gateway", "auth", "billing", "db", "common"])

    def test_diamonds_and_forest(self):
        g = parse_manifest("a: b, c\nb: d\nc: d\nd: e\nx: e\ny\nz: y, d\n")
        self.assertValidOrder(g, g.build_order(), list("abcdexyz"))

    def test_generated_dag(self):
        g = DepGraph()
        names = ["m%02d" % i for i in range(60)]
        for i, name in enumerate(names):
            g.add_module(name)
            for j in (i // 2, i // 3, i - 1, (i * 7) % (i or 1)):
                if 0 <= j < i:
                    g.add_dependency(name, names[j])
        order = g.build_order()
        self.assertValidOrder(g, order, names)
        self.assertEqual(order, g.build_order())

    def check_cycle(self, text, members):
        g = parse_manifest(text)
        with self.assertRaises(CycleError) as cm:
            g.build_order()
        msg = str(cm.exception)
        self.assertTrue(msg.startswith("dependency cycle: "), msg)
        for m in members:
            self.assertIn(m, msg)

    def test_real_cycles_still_detected(self):
        self.check_cycle("a: b\nb: c\nc: a\n", ["a", "b", "c"])
        self.check_cycle("solo: solo\n", ["solo"])
        self.check_cycle("top: left, right\nleft: base\nright: base\nbase: loop1\nloop1: loop2\nloop2: loop1\n",
                         ["loop1", "loop2"])
        self.check_cycle("x\ny: z\nz: y\n", ["y", "z"])

    def test_cycle_with_target(self):
        g = parse_manifest("ok: lib\nlib\nbad: p\np: q\nq: p\n")
        self.assertEqual(g.build_order(["ok"]), ["lib", "ok"])
        with self.assertRaises(CycleError):
            g.build_order(["bad"])


class HiddenCli(unittest.TestCase):
    def run_cli(self, *args):
        p = subprocess.run([sys.executable, "-m", "buildorder"] + list(args), cwd=WS, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True)
        return p.returncode, p.stdout.split(), p.stderr

    def test_services(self):
        code, lines, err = self.run_cli(SERVICES)
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(lines), ["auth", "billing", "common", "db", "gateway"])
        self.assertEqual(lines[-1], "gateway")
        self.assertEqual(lines[0], "common")
        self.assertLess(lines.index("db"), lines.index("auth"))
        self.assertLess(lines.index("db"), lines.index("billing"))

    def test_target(self):
        code, lines, err = self.run_cli(SERVICES, "--target", "billing")
        self.assertEqual(code, 0, err)
        self.assertEqual(lines, ["common", "db", "billing"])

    def test_cycle_exit_status(self):
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".txt")
        os.close(fd)
        try:
            with open(path, "w") as fh:
                fh.write("a: shared, b\nc: shared\nb: a\nshared\n")
            code, _, err = self.run_cli(path)
            self.assertEqual(code, 1)
            self.assertIn("dependency cycle", err)
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
