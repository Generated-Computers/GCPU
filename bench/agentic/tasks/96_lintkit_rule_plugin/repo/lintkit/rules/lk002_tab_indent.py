from ..registry import Rule, register


@register
class TabIndent(Rule):
    code = "LK002"
    name = "tab-indent"
    summary = "Indentation contains a tab"

    def check_line(self, lineno, line):
        indent = line[:len(line) - len(line.lstrip(" \t"))]
        if "\t" in indent:
            yield indent.index("\t") + 1, "tab in indentation"
