import os
import unittest

from buildorder import CycleError, DepGraph, ManifestError, load_manifest, parse_manifest

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


class TestManifest(unittest.TestCase):
    def test_parse(self):
        g = parse_manifest("# c\napp: api, web  # trailing\n\nweb:\napi: core\napi: log\n")
        self.assertEqual(g.modules(), ["api", "app", "core", "log", "web"])
        self.assertEqual(g.dependencies("api"), ["core", "log"])
        self.assertEqual(g.dependents("api"), ["app"])

    def test_bad_name(self):
        with self.assertRaises(ManifestError):
            parse_manifest("a b: c")


class TestOrder(unittest.TestCase):
    def test_chain(self):
        g = load_manifest(os.path.join(EXAMPLES, "simple.txt"))
        self.assertEqual(g.build_order(), ["core", "utils", "api", "app"])
        self.assertEqual(g.build_order(["utils"]), ["core", "utils"])

    def test_independent(self):
        g = DepGraph()
        for m in ("b", "a", "c"):
            g.add_module(m)
        self.assertEqual(g.build_order(), ["a", "b", "c"])

    def test_cycle(self):
        g = parse_manifest("a: b\nb: a\n")
        with self.assertRaises(CycleError) as cm:
            g.build_order()
        self.assertEqual(str(cm.exception), "dependency cycle: a -> b -> a")

    def test_unknown_target(self):
        with self.assertRaises(KeyError):
            parse_manifest("a").build_order(["zz"])


if __name__ == "__main__":
    unittest.main()
