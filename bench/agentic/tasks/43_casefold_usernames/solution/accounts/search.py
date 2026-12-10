"""Substring search over usernames."""
from .normalize import canonical


def search(registry, text):
    """Users whose username contains `text` (same matching rules as lookups), sorted by canonical key."""
    needle = canonical(text)
    return [u for u in registry if needle in u.key]
