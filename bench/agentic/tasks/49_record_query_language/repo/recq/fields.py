"""Dotted field access into nested records."""


class _Missing(object):
    def __repr__(self):
        return "MISSING"

    def __bool__(self):
        return False


MISSING = _Missing()


def get_field(record, path):
    """record['a']['b'] for path 'a.b', or MISSING if any part is absent (or not inside a dict)."""
    node = record
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return MISSING
        node = node[part]
    return node
