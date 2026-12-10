"""Per-client limits: one TokenBucket per key."""
import time
from collections import OrderedDict

from .bucket import TokenBucket


class KeyedLimiter(object):
    """KeyedLimiter(rate, capacity, clock=time.monotonic, max_keys=10000).

    Keeps one TokenBucket(rate, capacity, clock) per key (e.g. client IP), created on first use. When more than
    `max_keys` keys are tracked, the key used least recently is forgotten (it starts with a full bucket again)."""

    def __init__(self, rate, capacity, clock=time.monotonic, max_keys=10000):
        if max_keys < 1:
            raise ValueError("max_keys must be >= 1")
        self.rate, self.capacity, self.clock, self.max_keys = rate, capacity, clock, max_keys
        self._buckets = OrderedDict()

    def __len__(self):
        return len(self._buckets)

    def bucket(self, key):
        b = self._buckets.get(key)
        if b is None:
            b = self._buckets[key] = TokenBucket(self.rate, self.capacity, self.clock)
            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
        else:
            self._buckets.move_to_end(key)
        return b

    def allow(self, key, cost=1):
        return self.bucket(key).allow(cost)

    def retry_after(self, key, cost=1):
        """Whole seconds a client should wait (for the Retry-After header), rounded up; 0 if allowed now."""
        w = self.bucket(key).wait_time(cost)
        return int(w) + (1 if w > int(w) else 0)
