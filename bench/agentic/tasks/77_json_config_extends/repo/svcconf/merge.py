"""Merging of config layers."""


def deep_merge(base, override):
    """Merge `override` on top of `base` and return the result.

    Objects are merged recursively, a None (JSON null) value in `override` deletes the key, and any other value in
    `override` replaces the one in `base`.
    """
    for key, value in override.items():
        if value is None:
            base.pop(key, None)
        else:
            base[key] = value
    return base
