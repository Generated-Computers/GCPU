"""Checks the CONTRIBUTING.md checklist: tests/test_export.py, the docs section and the CHANGELOG entry."""
import io
import re
import sys
import unittest

bad = []

# 3. tests/test_export.py: at least 3 tests that exercise export and pass
try:
    src = open("tests/test_export.py", encoding="utf-8").read()
except OSError:
    src = None
    bad.append("tests/test_export.py missing")
if src is not None:
    if "export" not in src.lower():
        bad.append("tests/test_export.py does not exercise export")
    suite = unittest.TestLoader().discover("tests", pattern="test_export.py", top_level_dir="tests")
    n = suite.countTestCases()
    res = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    if n < 3:
        bad.append("tests/test_export.py has %d tests (at least 3 expected)" % n)
    if not res.wasSuccessful() or res.testsRun != n:
        bad.append("tests/test_export.py does not pass (%d failures, %d errors)" % (len(res.failures),
                                                                               len(res.errors)))

# 4. docs/commands.md: a `## export` section with usage, an options table and every option
doc = open("docs/commands.md", encoding="utf-8").read()
m = re.search(r"^## export[ \t]*\n(.*?)(?=^## |\Z)", doc, re.S | re.M)
if not m:
    bad.append("docs/commands.md has no '## export' section")
else:
    sec = m.group(1)
    for opt in ("--format", "--status", "--output"):
        if opt not in sec:
            bad.append("docs export section does not mention %s" % opt)
    if "Usage:" not in sec:
        bad.append("docs export section has no Usage: line")
    if not re.search(r"^\|.*\|\s*$", sec, re.M):
        bad.append("docs export section has no options table")
for c in ("add", "list", "done", "stats"):
    if not re.search(r"^## %s\s*$" % c, doc, re.M):
        bad.append("docs/commands.md lost the '## %s' section" % c)

# 5. CHANGELOG.md: a bullet mentioning export under [Unreleased] -> ### Added; old entries kept
log = open("CHANGELOG.md", encoding="utf-8").read()
m = re.search(r"^## \[Unreleased\][^\n]*\n(.*?)(?=^## \[|\Z)", log, re.S | re.M)
if not m:
    bad.append("CHANGELOG.md has no [Unreleased] section")
else:
    a = re.search(r"^### Added[ \t]*\n(.*?)(?=^##|\Z)", m.group(1), re.S | re.M)
    if not a:
        bad.append("CHANGELOG [Unreleased] has no '### Added' subsection")
    elif not any(l.lstrip().startswith(("- ", "* ")) and "export" in l.lower() for l in a.group(1).splitlines()):
        bad.append("CHANGELOG [Unreleased] / Added has no bullet about export")
for line in open("__grade__/orig_changelog.md", encoding="utf-8").read().splitlines():
    if line.strip() and line not in log:
        bad.append("CHANGELOG.md lost the line %r" % line)

if bad:
    print("FAIL: " + "\n  ".join(bad))
    sys.exit(1)
