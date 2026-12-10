"""Read-through cache in front of a Store."""
import copy

from .paths import is_ancestor
from .store import Store, _MISSING


class CachedStore(object):
    """Memoizes get() and section() of the wrapped Store (see README.md, "Caching")."""

    def __init__(self, store=None):
        self.store = store if store is not None else Store()
        self._values = {}      # path -> value returned by get()
        self._sections = {}    # path -> dict returned by section()
        self.hits = 0
        self.misses = 0

    def get(self, path, default=_MISSING):
        if path in self._values:
            self.hits += 1
            return copy.deepcopy(self._values[path])
        self.misses += 1
        try:
            value = self.store.get(path)
        except KeyError:
            if default is _MISSING:
                raise
            return default
        self._values[path] = value
        return copy.deepcopy(value)

    def section(self, path):
        if path in self._sections:
            self.hits += 1
            return copy.deepcopy(self._sections[path])
        self.misses += 1
        value = self.store.section(path)
        self._sections[path] = value
        return copy.deepcopy(value)

    def _invalidate(self, path):
        """Drop the cached entries of `path`, its ancestors and its descendants."""
        for cache in (self._values, self._sections):
            for key in list(cache):
                if key == path or is_ancestor(key, path) or is_ancestor(path, key):
                    del cache[key]

    def set(self, path, value):
        self.store.set(path, value)
        self._invalidate(path)

    def delete(self, path):
        self.store.delete(path)
        self._invalidate(path)

    def clear_cache(self):
        self._values.clear()
        self._sections.clear()

    def to_dict(self):
        return self.store.to_dict()
