"""textdiff: unified diffs for plain text files (see README.md)."""
from .diff import unified_diff
from .errors import PatchError
from .hunks import HunkHeader, parse_hunk_header
from .lines import join_lines, split_lines
from .stat import diffstat

__all__ = ["HunkHeader", "PatchError", "diffstat", "join_lines", "parse_hunk_header", "split_lines",
           "unified_diff"]
