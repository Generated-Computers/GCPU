"""Checks the conventions of CONTRIBUTING.md ("Adding a rule") for every registered rule."""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
for p in (ROOT, TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from lintkit import lint_text  # noqa: E402
from lintkit.registry import all_rules  # noqa: E402


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def table(section):
    """Rows (lists of cells, header excluded) of the table under `## <section>` in docs/rules/README.md."""
    text = read("docs", "rules", "README.md")
    m = re.search(r"^## %s[ \t]*\n(.*?)(?=^## |\Z)" % re.escape(section), text, re.S | re.M)
    rows = []
    for line in (m.group(1) if m else "").splitlines():
        line = line.strip()
        if line.startswith("|") and not set(line) <= set("|-: "):
            rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows[1:]


class ConventionTests(unittest.TestCase):
    def test_codes_contiguous_and_never_reused(self):
        active = [r.code for r in all_rules()]
        retired = [row[0] for row in table("Retired")]
        self.assertFalse(set(active) & set(retired), "a retired code was reused")
        numbers = sorted(int(c[2:]) for c in active + retired)
        self.assertEqual(numbers, list(range(1, len(numbers) + 1)), "codes must be assigned in sequence")

    def test_module_names(self):
        for r in all_rules():
            self.assertEqual(r.__module__, "lintkit.rules.%s_%s" % (r.code.lower(), r.name.replace("-", "_")))

    def test_summary_style(self):
        for r in all_rules():
            self.assertFalse(r.summary.endswith("."), r.code)
            self.assertNotIn("\n", r.summary, r.code)

    def test_rule_docs(self):
        for r in all_rules():
            doc = read("docs", "rules", r.code + ".md")
            self.assertEqual(doc.splitlines()[0], "# %s %s" % (r.code, r.name))
            self.assertNotIn("{{", doc, "%s.md still has template placeholders" % r.code)
            for heading in ("## What it flags", "## Why", "## Examples"):
                self.assertIn(heading, doc, r.code)

    def test_index_table(self):
        expected = [["[%s](%s.md)" % (r.code, r.code), r.name, r.summary] for r in all_rules()]
        self.assertEqual(table("Active rules"), expected)

    def test_fixtures(self):
        for r in all_rules():
            bad = lint_text(read("tests", "fixtures", r.code + "_bad.txt"), select=[r.code])
            good = lint_text(read("tests", "fixtures", r.code + "_good.txt"), select=[r.code])
            self.assertTrue(bad, "%s_bad.txt produces no %s finding" % (r.code, r.code))
            self.assertEqual(good, [], "%s_good.txt produces %s findings" % (r.code, r.code))

    def test_rule_test_classes(self):
        import test_rules
        for r in all_rules():
            cls = getattr(test_rules, "Test" + r.code, None)
            self.assertIsNotNone(cls, "tests/test_rules.py has no Test%s class" % r.code)
            self.assertEqual(cls.code, r.code)
            self.assertTrue([m for m in dir(cls) if m.startswith("test")], "Test%s has no tests" % r.code)
