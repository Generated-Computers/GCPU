"""Least-recently-used cache with optional time-to-live."""
import time
from collections import OrderedDict


class LRUCache:
    """Mapping of at most `capacity` entries; the least recently used entry is evicted first.

    get() and put() mark an entry as most recently used; `in`, len() and keys() do not.
    With `ttl`, an entry expires `ttl` seconds (by `clock`) after its last put(); every public method first drops
    expired entries (counted in stats()["expirations"])."""

    def __init__(self, capacity=128, ttl=None, clock=time.monotonic):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be > 0")
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        self._data = OrderedDict()     # key -> (value, put time)
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

    def _purge(self):
        if self.ttl is None:
            return
        now = self.clock()
        for key in [k for k, (_, t) in self._data.items() if now - t >= self.ttl]:
            del self._data[key]
            self.expirations += 1

    def get(self, key, default=None):
        self._purge()
        try:
            value, _ = self._data[key]
        except KeyError:
            self.misses += 1
            return default
        self._data.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key, value):
        self._purge()
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (value, self.clock() if self.ttl is not None else 0)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)
            self.evictions += 1

    def invalidate(self, key):
        """Remove a live entry; True if it was present."""
        self._purge()
        if key in self._data:
            del self._data[key]
            return True
        return False

    def __contains__(self, key):
        self._purge()
        return key in self._data

    def __len__(self):
        self._purge()
        return len(self._data)

    def keys(self):
        """Keys from least to most recently used."""
        self._purge()
        return list(self._data)

    def clear(self):
        """Drop all entries (statistics are kept)."""
        self._data.clear()

    def stats(self):
        self._purge()
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                "expirations": self.expirations, "size": len(self._data)}
