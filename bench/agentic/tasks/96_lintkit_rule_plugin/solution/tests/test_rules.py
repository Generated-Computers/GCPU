"""Per-rule tests: one TestLKNNN(RuleCase) class per rule (see CONTRIBUTING.md)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lintkit import lint_text  # noqa: E402

FIXTURES = os.path.join(ROOT, "tests", "fixtures")


class RuleCase(unittest.TestCase):
    code = None  # set by subclasses

    def findings(self, text):
        """(line, col, message) of this rule's findings in `text`."""
        return [(f.line, f.col, f.message) for f in lint_text(text, select=[self.code])]

    def fixture(self, kind):
        with open(os.path.join(FIXTURES, "%s_%s.txt" % (self.code, kind)), encoding="utf-8") as f:
            return f.read()


class TestLK001(RuleCase):
    code = "LK001"

    def test_bad_fixture(self):
        self.assertEqual(self.findings(self.fixture("bad")),
                         [(1, 12, "trailing whitespace"), (3, 2, "trailing whitespace")])

    def test_good_fixture(self):
        self.assertEqual(self.findings(self.fixture("good")), [])

    def test_blank_line_with_spaces(self):
        self.assertEqual(self.findings("a\n   \n"), [(2, 1, "trailing whitespace")])


class TestLK002(RuleCase):
    code = "LK002"

    def test_bad_fixture(self):
        self.assertEqual(self.findings(self.fixture("bad")),
                         [(1, 1, "tab in indentation"), (2, 3, "tab in indentation")])

    def test_good_fixture(self):
        self.assertEqual(self.findings(self.fixture("good")), [])


class TestLK003(RuleCase):
    code = "LK003"

    def test_bad_fixture(self):
        self.assertEqual(self.findings(self.fixture("bad")), [(1, 101, "line too long (120 > 100)")])

    def test_good_fixture(self):
        self.assertEqual(self.findings(self.fixture("good")), [])


class TestLK005(RuleCase):
    code = "LK005"

    def test_bad_fixture(self):
        self.assertEqual(self.findings(self.fixture("bad")), [(2, 1, "merge conflict marker"),
                                                              (4, 1, "merge conflict marker"),
                                                              (6, 1, "merge conflict marker")])

    def test_good_fixture(self):
        self.assertEqual(self.findings(self.fixture("good")), [])

    def test_separator_with_trailing_space(self):
        self.assertEqual(self.findings("=======  \n"), [(1, 1, "merge conflict marker")])


class TestLK006(RuleCase):
    code = "LK006"

    def test_bad_fixture(self):
        self.assertEqual(self.findings(self.fixture("bad")), [
            (1, 3, "TODO without owner"),
            (2, 3, "FIXME without owner"),
            (3, 3, "TODO without owner"),
            (4, 3, "TODO without owner"),
            (5, 3, "TODO without owner"),
            (5, 21, "FIXME without owner"),
        ])

    def test_good_fixture(self):
        self.assertEqual(self.findings(self.fixture("good")), [])

    def test_owner_must_follow_immediately(self):
        self.assertEqual(self.findings("x  # TODO (alice) later\n"), [(1, 6, "TODO without owner")])

    def test_bad_owner_names(self):
        for text in ("TODO()", "TODO(Alice)", "TODO(9lives)", "TODO(al ice)", "TODO(alice"):
            self.assertEqual(self.findings(text), [(1, 1, "TODO without owner")], text)

    def test_whole_word_upper_case_only(self):
        self.assertEqual(self.findings("todo TODOS MYTODO TODO_LATER Fixme\n"), [])
        self.assertEqual(self.findings("TODO-list\n"), [(1, 1, "TODO without owner")])
