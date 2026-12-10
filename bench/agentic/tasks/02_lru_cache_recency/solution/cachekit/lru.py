"""Least-recently-used cache built on OrderedDict."""
from collections import OrderedDict

_MISSING = object()


class LRUCache(object):
    """Fixed-capacity mapping that evicts the least recently used key.

    The underlying OrderedDict is kept in recency order: the first key is the
    least recently used one, the last key the most recently used one.
    """

    def __init__(self, capacity=128):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._data = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __len__(self):
        return len(self._data)

    def __contains__(self, key):
        return key in self._data

    def __repr__(self):
        return "LRUCache(capacity=%d, size=%d)" % (self.capacity, len(self._data))

    def get(self, key, default=None):
        """Return the cached value (and count a hit) or `default` (and count a miss)."""
        value = self._data.get(key, _MISSING)
        if value is _MISSING:
            self.misses += 1
            return default
        self.hits += 1
        self._data.move_to_end(key)
        return value

    def peek(self, key, default=None):
        """Return the cached value without touching recency or the counters."""
        return self._data.get(key, default)

    def put(self, key, value):
        """Insert or update `key`."""
        if key in self._data:
            self._data[key] = value
            self._data.move_to_end(key)
            return
        if len(self._data) >= self.capacity:
            self._evict()
        self._data[key] = value

    def pop(self, key, default=None):
        return self._data.pop(key, default)

    def clear(self):
        self._data.clear()

    def keys(self):
        """Keys from least to most recently used."""
        return list(self._data.keys())

    def _evict(self):
        self._data.popitem(last=False)
        self.evictions += 1
