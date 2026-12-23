import ast
import configparser
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://github.com/example/tinyqueue/compare/"


def sections(text):
    """{heading: body lines (stripped of blank edges and link references)} for every '## ' heading, in order."""
    out, cur = [], None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = (line.rstrip(), [])
            out.append(cur)
        elif cur is not None and not re.match(r"^\[[^\]]+\]: ", line):
            cur[1].append(line.rstrip())
    res = []
    for head, body in out:
        while body and not body[0]:
            body.pop(0)
        while body and not body[-1]:
            body.pop()
        res.append((head, body))
    return res


def preamble(text):
    return text[:text.index("\n## ")].rstrip()


class Hidden(unittest.TestCase):
    def test_versions(self):
        cp = configparser.ConfigParser()
        cp.read("setup.cfg")
        self.assertEqual(cp["metadata"]["version"], "2.4.0")
        import tinyqueue
        self.assertEqual(tinyqueue.__version__, "2.4.0")
        with open("docs/conf.py") as f:
            tree = ast.parse(f.read())
        values = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):   # ast.Str: gone in 3.12
                    values[node.targets[0].id] = node.value.value
        self.assertEqual((values.get("release"), values.get("version")), ("2.4.0", "2.4"))
        with open("README.md") as f:
            self.assertIn("tinyqueue==2.4.0", f.read())

    def test_changelog(self):
        with open(os.path.join(HERE, "CHANGELOG.orig.md")) as f:
            orig = f.read()
        with open("CHANGELOG.md") as f:
            new = f.read()
        self.assertEqual(preamble(new), preamble(orig))
        old_secs, new_secs = sections(orig), sections(new)
        self.assertEqual([h for h, _ in new_secs],
                         ["## [Unreleased]", "## [2.4.0] - 2026-12-01", "## [2.3.1] - 2026-10-02",
                          "## [2.3.0] - 2026-08-14"])
        self.assertEqual(new_secs[0][1], [], "Unreleased section must be empty")
        self.assertEqual(new_secs[1][1], old_secs[0][1], "2.4.0 must contain the former Unreleased entries")
        self.assertEqual(new_secs[2:], old_secs[1:], "older sections must not change")
        links = [l.strip() for l in new.splitlines() if re.match(r"^\[[^\]]+\]: ", l)]
        self.assertEqual(links, [
            "[Unreleased]: " + BASE + "v2.4.0...HEAD",
            "[2.4.0]: " + BASE + "v2.3.1...v2.4.0",
            "[2.3.1]: " + BASE + "v2.3.0...v2.3.1",
            "[2.3.0]: " + BASE + "v2.2.0...v2.3.0",
        ])


if __name__ == "__main__":
    unittest.main()
