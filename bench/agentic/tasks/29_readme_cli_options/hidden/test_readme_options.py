import argparse
import re
import unittest

from logslice.cli import build_parser

NO_VALUE = (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._CountAction, argparse._VersionAction,
            argparse._StoreConstAction)


def expected_rows():
    rows = {}
    for action in build_parser()._actions:
        if not action.option_strings or isinstance(action, argparse._HelpAction):
            continue
        if isinstance(action, NO_VALUE) or action.default is None:
            default = "-"
        else:
            default = "`%s`" % (action.default,)
        rows[frozenset(action.option_strings)] = default
    return rows


def readme_rows():
    with open("README.md") as f:
        lines = f.read().splitlines()
    start = next(i for i, l in enumerate(lines) if re.match(r"#+\s*Options\s*$", l.strip()))
    i = start + 1
    while i < len(lines) and not lines[i].strip().startswith("|"):
        i += 1
    table = []
    while i < len(lines) and lines[i].strip().startswith("|"):
        table.append(lines[i].strip())
        i += 1
    return table


class Hidden(unittest.TestCase):
    def test_options_table(self):
        table = readme_rows()
        self.assertGreaterEqual(len(table), 3, "no Options table found")
        header = [c.strip() for c in table[0].strip("|").split("|")]
        self.assertEqual(header, ["Option", "Default", "Description"])
        self.assertTrue(re.match(r"^\|[\s:|-]+\|$", table[1]), "missing separator row: " + table[1])
        want = expected_rows()
        seen = {}
        for row in table[2:]:
            cells = [c.strip() for c in row[1:-1].split("|")] if row.endswith("|") else None
            self.assertTrue(cells and len(cells) >= 3, "malformed row: " + row)
            opt, default, desc = cells[0], cells[1], "|".join(cells[2:]).strip()
            self.assertTrue(re.match(r"^`[^`]+`(, `[^`]+`)*$", opt), "bad Option cell: " + row)
            flags = frozenset(re.findall(r"`([^`]+)`", opt))
            self.assertIn(flags, want, "row does not match any parser option (missing/extra flags?): " + row)
            self.assertNotIn(flags, seen, "option documented twice: " + row)
            seen[flags] = default
            self.assertEqual(default, want[flags], "wrong default for %s" % opt)
            self.assertTrue(desc, "empty description: " + row)
        missing = [sorted(f) for f in want if f not in seen]
        self.assertEqual(missing, [], "options missing from README")


if __name__ == "__main__":
    unittest.main()
