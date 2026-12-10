import time


class TokenBucket:
    """A token bucket holding up to `capacity` tokens, refilled continuously at `rate` tokens per second.

    The bucket starts full. try_acquire(n) takes n tokens if they are available.
    """

    def __init__(self, rate, capacity):
        self.rate = float(rate)
        self.capacity = capacity
        self._tokens = float(capacity)
        self._last = time.time()

    def _refill(self):
        now = time.time()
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
