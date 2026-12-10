"""Hunk headers of unified diffs: '@@ -OLD_START[,OLD_COUNT] +NEW_START[,NEW_COUNT] @@'."""
import re
from collections import namedtuple

from .errors import PatchError

HunkHeader = namedtuple("HunkHeader", "old_start old_count new_start new_count")

_HEADER = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_hunk_header(line):
    """'@@ -3,4 +3,5 @@' -> HunkHeader(3, 4, 3, 5). An omitted count means 1: '@@ -7 +7,2 @@' -> (7, 1, 7, 2).

    Line numbers are 1-based; a range with count 0 starts at the line *before* the (empty) range, so
    '@@ -0,0 +1,2 @@' adds two lines to an empty file. Text after the closing '@@' is ignored.
    Raises PatchError('malformed patch: ...') if the line is not a hunk header."""
    m = _HEADER.match(line)
    if not m:
        raise PatchError("malformed patch: bad hunk header %r" % line.rstrip("\n"))
    old_count = int(m.group(2)) if m.group(2) is not None else 1
    new_count = int(m.group(4)) if m.group(4) is not None else 1
    return HunkHeader(int(m.group(1)), old_count, int(m.group(3)), new_count)


def format_range(start, stop):
    """Format the 0-based half-open line range [start, stop) for a hunk header (GNU diff style)."""
    length = stop - start
    if length == 1:
        return "%d" % (start + 1)
    if length == 0:
        return "%d,0" % start
    return "%d,%d" % (start + 1, length)
