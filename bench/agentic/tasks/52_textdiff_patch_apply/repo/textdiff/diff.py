"""Producing unified diffs."""
import difflib

from .hunks import format_range
from .lines import NO_NEWLINE, split_lines


def _body(prefix, line):
    if line.endswith("\n"):
        return [prefix + line]
    return [prefix + line + "\n", NO_NEWLINE]


def unified_diff(old, new, old_name="a", new_name="b", context=3):
    """Unified diff turning text `old` into text `new` ('' if they are equal).

    Starts with '--- old_name' / '+++ new_name' header lines, followed by the hunks. A line without a trailing
    newline (only possible as the last line of a text) is followed by '\\ No newline at end of file'."""
    a, b = split_lines(old), split_lines(new)
    if a == b:
        return ""
    out = ["--- %s\n" % old_name, "+++ %s\n" % new_name]
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for group in matcher.get_grouped_opcodes(context):
        i1, i2 = group[0][1], group[-1][2]
        j1, j2 = group[0][3], group[-1][4]
        out.append("@@ -%s +%s @@\n" % (format_range(i1, i2), format_range(j1, j2)))
        for tag, a1, a2, b1, b2 in group:
            if tag == "equal":
                for line in a[a1:a2]:
                    out.extend(_body(" ", line))
                continue
            for line in a[a1:a2]:
                out.extend(_body("-", line))
            for line in b[b1:b2]:
                out.extend(_body("+", line))
    return "".join(out)
