from ..registry import Rule, register


@register
class TrailingWhitespace(Rule):
    code = "LK001"
    name = "trailing-whitespace"
    summary = "Line ends with spaces or tabs"

    def check_line(self, lineno, line):
        stripped = line.rstrip(" \t")
        if len(stripped) < len(line):
            yield len(stripped) + 1, "trailing whitespace"
