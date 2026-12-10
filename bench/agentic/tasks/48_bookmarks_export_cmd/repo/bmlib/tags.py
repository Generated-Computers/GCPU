"""Tag normalization."""
import re

TAG_RE = re.compile(r"[a-z0-9-]+\Z")


def normalize_tag(tag):
    """' Python ' -> 'python'. Raises ValueError("invalid tag 'x y'") for anything but a-z, 0-9 and '-'."""
    t = tag.strip().lower()
    if not TAG_RE.match(t):
        raise ValueError("invalid tag %r" % tag)
    return t
