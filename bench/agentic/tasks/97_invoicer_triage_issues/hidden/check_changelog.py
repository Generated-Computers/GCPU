"""CHANGELOG.md: under ## [Unreleased] a ### Fixed subsection with a bullet mentioning each issue."""
import re
import sys

text = open("CHANGELOG.md", encoding="utf-8", errors="replace").read().replace("\r\n", "\n")
m = re.search(r"^## \[Unreleased\][^\n]*\n(.*?)(?=^## \[|\Z)", text, re.M | re.S)
if not m:
    sys.exit("FAIL: CHANGELOG.md has no '## [Unreleased]' section")
unrel = m.group(1)
f = re.search(r"^### Fixed[ \t]*\n(.*?)(?=^#|\Z)", unrel, re.M | re.S)
if not f:
    sys.exit("FAIL: no '### Fixed' subsection under '## [Unreleased]' in CHANGELOG.md")
bullets, cur = [], None
for line in f.group(1).split("\n"):
    if re.match(r"^[-*] ", line):
        cur = [line]
        bullets.append(cur)
    elif cur is not None and line.strip() and line[:1] in " \t":
        cur.append(line)
    else:
        cur = None
bullets = [" ".join(b) for b in bullets]
for n in ("12", "15", "18"):
    if not any(re.search(r"#%s\b" % n, b) for b in bullets):
        sys.exit("FAIL: no bullet mentioning #%s under [Unreleased] / ### Fixed in CHANGELOG.md" % n)
for rel in ("## [0.4.0] - 2024-02-12", "## [0.3.0] - 2024-01-08", "## [0.2.0] - 2023-12-01"):
    if rel not in text:
        sys.exit("FAIL: CHANGELOG.md lost the section %r" % rel)
