from ..registry import Rule, register


@register
class ConflictMarker(Rule):
    code = "LK005"
    name = "conflict-marker"
    summary = "Leftover merge conflict marker"

    def check_line(self, lineno, line):
        if line.startswith(("<<<<<<<", ">>>>>>>")) or line.rstrip() == "=======":
            yield 1, "merge conflict marker"
