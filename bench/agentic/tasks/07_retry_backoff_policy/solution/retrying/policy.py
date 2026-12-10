"""Backoff schedule and retry policy."""


class Backoff(object):
    """Exponential backoff: the delay before retry n (n = 1, 2, ...) is
    base * factor ** (n - 1), capped at max_delay."""

    def __init__(self, base=0.5, factor=2.0, max_delay=30.0):
        if base < 0 or max_delay < 0:
            raise ValueError("base and max_delay must be >= 0")
        if factor < 1:
            raise ValueError("factor must be >= 1")
        self.base = base
        self.factor = factor
        self.max_delay = max_delay

    def __repr__(self):
        return "Backoff(base=%r, factor=%r, max_delay=%r)" % (self.base, self.factor, self.max_delay)

    def delay(self, retry_number):
        """Seconds to wait before retry number `retry_number` (1-based)."""
        if retry_number < 1:
            raise ValueError("retry_number must be >= 1")
        return min(self.base * self.factor ** (retry_number - 1), self.max_delay)

    def delays(self, count):
        """The first `count` delays."""
        return [self.delay(n) for n in range(1, count + 1)]


class RetryPolicy(object):
    """How often to try and which exceptions are worth retrying."""

    def __init__(self, max_attempts=3, backoff=None, retry_on=Exception):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.max_attempts = max_attempts
        self.backoff = backoff if backoff is not None else Backoff()
        if isinstance(retry_on, type):
            retry_on = (retry_on,)
        self.retry_on = tuple(retry_on)

    def should_retry(self, exc):
        return isinstance(exc, self.retry_on)
