"""Recursive dict merging."""


def deep_merge(base, override):
    """Return a new dict with `override` merged into `base`; neither input is modified.

    Nested dicts are merged recursively; any other value from `override` (scalars,
    lists) replaces the value from `base`.
    """
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result
