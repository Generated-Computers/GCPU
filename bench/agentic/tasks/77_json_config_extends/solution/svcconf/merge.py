"""Merging of config layers."""


def _clean(value):
    """A deep copy of `value` with null-valued keys removed from every object."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def deep_merge(base, override):
    """Merge `override` on top of `base` and return the result as a new dict (neither argument is modified).

    Objects are merged recursively, a None (JSON null) value in `override` deletes the key, and any other value in
    `override` replaces the one in `base`. The result never contains None values.
    """
    result = _clean(base)
    for key, value in override.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = _clean(value)
    return result
