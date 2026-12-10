"""Check CHANGELOG.rst: empty Unreleased section, then the 1.9.0 section with the old Unreleased entries, older
sections unchanged, every heading underlined with dashes of the same length."""
import sys


def sections(text):
    lines = text.rstrip("\n").split("\n")
    heads = [i for i in range(len(lines) - 1)
             if lines[i].strip() and set(lines[i + 1]) == {"-"} and i > 1]
    out = []
    for n, i in enumerate(heads):
        end = heads[n + 1] if n + 1 < len(heads) else len(lines)
        body = [l for l in lines[i + 2:end] if l.strip()]
        out.append((lines[i], lines[i + 1], body, i))
    return lines, out


def main():
    orig_lines, orig = sections(open(sys.argv[1]).read())
    new_text = open("CHANGELOG.rst").read()
    lines, new = sections(new_text)
    if lines[:2] != ["Changelog", "========="]:
        sys.exit("CHANGELOG.rst: the 'Changelog' title changed")
    titles = [s[0] for s in new]
    want_titles = ["Unreleased", "1.9.0 (2026-12-01)"] + [s[0] for s in orig[1:]]
    if titles != want_titles:
        sys.exit("CHANGELOG.rst section headings are %r, want %r" % (titles, want_titles))
    for title, under, body, i in new:
        if under != "-" * len(title):
            sys.exit("CHANGELOG.rst: heading %r is underlined with %d dashes, want %d" % (title, len(under), len(title)))
        if lines[i - 1].strip():
            sys.exit("CHANGELOG.rst: no blank line before heading %r" % title)
    if new[0][2]:
        sys.exit("CHANGELOG.rst: the Unreleased section is not empty: %r" % new[0][2])
    if new[1][2] != orig[0][2]:
        sys.exit("CHANGELOG.rst: the 1.9.0 section has %r, want the former Unreleased entries %r" % (new[1][2], orig[0][2]))
    old_tail = "\n".join(orig_lines[orig[1][3]:])
    new_tail = "\n".join(lines[new[2][3]:])
    if old_tail != new_tail:
        sys.exit("CHANGELOG.rst: the older sections (1.8.2 and before) were changed")
    print("changelog ok")


main()
