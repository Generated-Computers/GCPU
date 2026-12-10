from ..registry import Rule, register


@register
class LineTooLong(Rule):
    code = "LK003"
    name = "line-too-long"
    summary = "Line is longer than 100 characters"
    max_length = 100

    def check_line(self, lineno, line):
        if len(line) > self.max_length:
            yield self.max_length + 1, "line too long (%d > %d)" % (len(line), self.max_length)
