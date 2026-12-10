"""Summaries of unified diffs."""
from collections import namedtuple

from .hunks import parse_hunk_header

Stat = namedtuple("Stat", "hunks added removed")


def diffstat(patch):
    """Count hunks, added and removed lines of a unified diff."""
    hunks = added = removed = 0
    in_hunk = False
    for line in patch.splitlines():
        if line.startswith("@@"):
            parse_hunk_header(line)
            hunks += 1
            in_hunk = True
        elif not in_hunk:
            continue
        elif line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return Stat(hunks, added, removed)


def format_stat(stat):
    return "%d hunks, +%d -%d" % stat
