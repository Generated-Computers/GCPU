"""Token-bucket rate limiting."""
import time


class TokenBucket(object):
    """A token bucket.

    TokenBucket(rate, capacity, clock=time.monotonic): `rate` tokens are added per second of `clock` time
    (`clock` is a zero-argument function returning seconds as a number), up to `capacity` tokens. The bucket
    starts full. rate <= 0 or capacity < 1 raises ValueError.

    If the clock ever reads earlier than the latest reading the bucket has seen, no tokens are added or
    removed; refilling resumes once the clock passes that latest reading again (time is counted only once).
    """

    def __init__(self, rate, capacity, clock=time.monotonic):
        if rate <= 0:
            raise ValueError("rate must be > 0")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.rate = float(rate)
        self.capacity = capacity
        self._clock = clock
        self._tokens = float(capacity)
        self._last = clock()

    def __repr__(self):
        return "TokenBucket(rate=%g, capacity=%s, tokens=%.3f)" % (self.rate, self.capacity, self._tokens)

    def _refill(self):
        now = self._clock()
        if now > self._last:
            self._tokens = min(float(self.capacity), self._tokens + (now - self._last) * self.rate)
            self._last = now

    def _check_cost(self, cost):
        if cost <= 0 or cost > self.capacity:
            raise ValueError("cost must be > 0 and <= capacity (%s)" % self.capacity)

    @property
    def tokens(self):
        """Tokens available now."""
        self._refill()
        return self._tokens

    def allow(self, cost=1):
        """Take `cost` tokens and return True if at least `cost` tokens are available; otherwise return False
        and take nothing. cost <= 0 or cost > capacity raises ValueError (such a request could never pass)."""
        self._check_cost(cost)
        self._refill()
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    def wait_time(self, cost=1):
        """Seconds until allow(cost) would succeed if nothing else takes tokens: 0.0 if it would succeed now.
        Does not take any tokens. Same ValueError rule as allow()."""
        self._check_cost(cost)
        self._refill()
        if self._tokens >= cost:
            return 0.0
        return (cost - self._tokens) / self.rate
