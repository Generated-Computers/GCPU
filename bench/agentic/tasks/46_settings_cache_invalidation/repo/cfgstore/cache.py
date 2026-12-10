"""Read-through cache in front of a Store."""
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
            return self._values[path]
        self.misses += 1
        try:
            value = self.store.get(path)
        except KeyError:
            if default is _MISSING:
                raise
            return default
        self._values[path] = value
        return value

    def section(self, path):
        if path in self._sections:
            self.hits += 1
            return self._sections[path]
        self.misses += 1
        value = self.store.section(path)
        self._sections[path] = value
        return value

    def set(self, path, value):
        self.store.set(path, value)
        self._values.pop(path, None)
        self._sections.pop(path, None)

    def delete(self, path):
        self.store.delete(path)

    def clear_cache(self):
        self._values.clear()
        self._sections.clear()

    def to_dict(self):
        return self.store.to_dict()
