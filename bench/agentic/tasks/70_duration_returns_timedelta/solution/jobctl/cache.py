"""A small cache whose entries expire after a time-to-live."""
import time

from jobctl.durations import parse_duration


class TTLCache:
    def __init__(self, ttl="5m", clock=time.time):
        self.ttl = parse_duration(ttl).total_seconds()
        self.clock = clock
        self._data = {}

    def set(self, key, value):
        self._data[key] = (value, self.clock() + self.ttl)

    def get(self, key, default=None):
        """The value, or default when it is missing or expired (expired at exactly set time + ttl)."""
        item = self._data.get(key)
        if item is None:
            return default
        value, expires = item
        if self.clock() >= expires:
            del self._data[key]
            return default
        return value

    def __len__(self):
        now = self.clock()
        return sum(1 for _, exp in self._data.values() if now < exp)
