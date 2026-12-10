import io
import os
import re
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lintkit import lint_text, registry  # noqa: E402
from lintkit.cli import main  # noqa: E402


class ApiTests(unittest.TestCase):
    def test_sorted_by_line_col_code(self):
        found = lint_text("ok\n\tx  \n", path="f.txt")
        self.assertEqual([(f.line, f.col, f.code) for f in found], [(2, 1, "LK002"), (2, 3, "LK001")])
        self.assertEqual(found[0].path, "f.txt")

    def test_select(self):
        self.assertEqual([f.code for f in lint_text("\tx  \n", select=["LK001"])], ["LK001"])

    def test_unknown_code(self):
        with self.assertRaises(ValueError):
            lint_text("x", select=["LK999"])


class RegistryTests(unittest.TestCase):
    def test_codes_sorted(self):
        codes = [r.code for r in registry.all_rules()]
        self.assertEqual(codes, sorted(codes))
        self.assertEqual(registry.get("LK003").name, "line-too-long")

    def test_register_validates(self):
        class Bad(registry.Rule):
            code, name, summary = "X1", "bad", "Bad"
        with self.assertRaises(ValueError):
            registry.register(Bad)

        class Dup(registry.Rule):
            code, name, summary = "LK001", "dup", "Dup"
        with self.assertRaises(ValueError):
            registry.register(Dup)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def write(self, name, text):
        p = os.path.join(self.dir, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        return p

    def run_cli(self, *argv):
        out = io.StringIO()
        return main(list(argv), out=out), out.getvalue()

    def test_findings(self):
        p = self.write("a.txt", "x \n\ty\n")
        rc, out = self.run_cli(p)
        self.assertEqual(rc, 1)
        self.assertEqual(out.splitlines(), ["%s:1:2: LK001 trailing whitespace" % p,
                                            "%s:2:1: LK002 tab in indentation" % p])

    def test_clean_file(self):
        self.assertEqual(self.run_cli(self.write("ok.txt", "fine\n")), (0, ""))

    def test_select_is_case_insensitive(self):
        p = self.write("a.txt", "x \n\ty\n")
        rc, out = self.run_cli("--select", "lk002", p)
        self.assertEqual(out, "%s:2:1: LK002 tab in indentation\n" % p)

    def test_unknown_select_is_usage_error(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_cli("--select", "LK999", self.write("a.txt", "x\n"))
        self.assertEqual(cm.exception.code, 2)

    def test_list_rules(self):
        rc, out = self.run_cli("--list-rules")
        lines = out.splitlines()
        self.assertEqual(lines[0], "LK001 trailing-whitespace: Line ends with spaces or tabs")
        for line in lines:
            self.assertRegex(line, r"^LK\d{3} [a-z0-9-]+: \S.*$")
        self.assertEqual(lines, sorted(lines))
