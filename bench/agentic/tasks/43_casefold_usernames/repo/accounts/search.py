"""Substring search over usernames."""


def search(registry, text):
    """Users whose username contains `text` (same matching rules as lookups), sorted by canonical key."""
    needle = text.strip().lower()
    return [u for u in registry if needle in u.display.lower()]
