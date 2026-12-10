"""Version numbers: dot-separated non-negative integers ('1', '2.0', '1.10.3').

Versions compare numerically, part by part, with missing parts counting as 0: 1.2 == 1.2.0 < 1.10.
"""
import re

from .errors import VersionError

_VERSION = re.compile(r"\d+(\.\d+)*")


def parse_version(text):
    """'1.10.3' -> (1, 10, 3). Raises VersionError for anything else."""
    text = text.strip()
    if not _VERSION.fullmatch(text):
        raise VersionError("invalid version %r" % text)
    parts = [int(p) for p in text.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def version_key(text):
    """Sort key for version strings (numeric, '1.2' == '1.2.0')."""
    return parse_version(text)


def sort_versions(versions, reverse=False):
    """Version strings sorted numerically (lowest first unless reverse=True)."""
    return sorted(versions, key=version_key, reverse=reverse)
