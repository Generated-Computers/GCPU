"""Running the rules over a text or a file."""
from collections import namedtuple

from .registry import all_rules

Finding = namedtuple("Finding", "path line col code message")


def lint_text(text, path="<text>", select=None):
    """Findings for `text`, sorted by (line, col, code). `select` limits the run to these rule codes."""
    rules = all_rules()
    if select is not None:
        wanted = set(select)
        unknown = sorted(wanted - {r.code for r in rules})
        if unknown:
            raise ValueError("unknown rule code(s): " + ", ".join(unknown))
        rules = [r for r in rules if r.code in wanted]
    found = []
    for cls in rules:
        for line, col, message in cls().check_text(text):
            found.append(Finding(path, line, col, cls.code, message))
    return sorted(found, key=lambda f: (f.line, f.col, f.code))


def lint_file(path, select=None):
    with open(path, encoding="utf-8") as f:
        return lint_text(f.read(), path, select)


def format_finding(f):
    """`path:line:col: CODE message`"""
    return "%s:%d:%d: %s %s" % (f.path, f.line, f.col, f.code, f.message)
