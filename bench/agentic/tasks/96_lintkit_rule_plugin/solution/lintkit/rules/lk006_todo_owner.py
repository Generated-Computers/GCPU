import re

from ..registry import Rule, register

KEYWORD = re.compile(r"(?<![A-Za-z0-9_])(TODO|FIXME)(?![A-Za-z0-9_])")
OWNER = re.compile(r"\([a-z][a-z0-9_-]*\)")


@register
class TodoOwner(Rule):
    code = "LK006"
    name = "todo-owner"
    summary = "TODO or FIXME without an owner"

    def check_line(self, lineno, line):
        for m in KEYWORD.finditer(line):
            if not OWNER.match(line, m.end()):
                yield m.start() + 1, "%s without owner" % m.group(1)
