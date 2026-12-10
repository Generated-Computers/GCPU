"""The plain (uncached) settings store."""
import copy

from .paths import split_path

_MISSING = object()


class Store(object):
    """Nested dict of settings addressed by dotted paths (see README.md)."""

    def __init__(self, data=None):
        self._root = copy.deepcopy(data) if data is not None else {}

    def _lookup(self, path):
        node = self._root
        for part in split_path(path):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(path)
            node = node[part]
        return node

    def get(self, path, default=_MISSING):
        """Value at `path` (an independent copy), or `default` if the path does not exist."""
        try:
            value = self._lookup(path)
        except KeyError:
            if default is _MISSING:
                raise
            return default
        return copy.deepcopy(value)

    def section(self, path):
        """The dict at `path` (an independent copy); TypeError if the value there is not a dict."""
        value = self._lookup(path)
        if not isinstance(value, dict):
            raise TypeError("%r is not a section" % path)
        return copy.deepcopy(value)

    def set(self, path, value):
        """Store (a copy of) `value` at `path`, creating missing intermediate sections."""
        parts = split_path(path)
        if not parts:
            raise ValueError("cannot set the root path")
        node = self._root
        for i, part in enumerate(parts[:-1]):
            if part not in node:
                node[part] = {}
            node = node[part]
            if not isinstance(node, dict):
                raise TypeError("cannot set %r: %r is not a section" % (path, ".".join(parts[:i + 1])))
        node[parts[-1]] = copy.deepcopy(value)

    def delete(self, path):
        """Remove the value at `path`."""
        parts = split_path(path)
        if not parts:
            raise ValueError("cannot delete the root path")
        parent = self._lookup(".".join(parts[:-1]))
        if not isinstance(parent, dict) or parts[-1] not in parent:
            raise KeyError(path)
        del parent[parts[-1]]

    def to_dict(self):
        """A copy of the whole tree."""
        return copy.deepcopy(self._root)
