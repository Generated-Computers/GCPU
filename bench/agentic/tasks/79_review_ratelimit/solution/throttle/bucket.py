import time


class TokenBucket:
    """A token bucket holding up to `capacity` tokens, refilled continuously at `rate` tokens per second.

    The bucket starts full. try_acquire(n) takes n tokens if they are available. `clock` is a zero-argument
    callable returning seconds as a float (default: time.monotonic); tests can pass a fake clock.
    """

    def __init__(self, rate, capacity, clock=None):
        if not rate > 0:
            raise ValueError("rate must be > 0, got %r" % (rate,))
        if not capacity >= 1:
            raise ValueError("capacity must be >= 1, got %r" % (capacity,))
        self.rate = float(rate)
        self.capacity = capacity
        self._clock = clock if clock is not None else time.monotonic
        self._tokens = float(capacity)
        self._last = self._clock()

    def _refill(self):
        now = self._clock()
        elapsed = now - self._last
        self._last = now
        self._tokens = min(float(self.capacity), self._tokens + elapsed * self.rate)

    def try_acquire(self, n=1):
        """Take `n` tokens and return True, or return False (taking nothing) if fewer than `n` are available."""
        self._refill()
        if self._tokens >= n:
            self._tokens -= n
            return True
        return False

    def available(self):
        """Number of tokens currently available (a float)."""
        self._refill()
        return self._tokens
