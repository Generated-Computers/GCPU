"""Shared private text helpers of textkit.formatting (ANSI-aware measuring and padding)."""
import re

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _visible_len(text):
    """Length of `text` as shown on a terminal: ANSI colour codes take no space."""
    return len(_ANSI_RE.sub("", text))


def _pad(text, width, align="left"):
    """Pad `text` with spaces to `width` visible characters.

    align is "left", "right" or "center" (an odd leftover space goes to the right). Text that is already wide
    enough is returned unchanged.
    """
    gap = width - _visible_len(text)
    if gap <= 0:
        return text
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap
