"""throttle: token-bucket rate limiting for our internal APIs."""
from .bucket import TokenBucket
from .decorators import RateLimited, rate_limited
from .parse import parse_rate

__all__ = ["TokenBucket", "RateLimited", "rate_limited", "parse_rate", "bucket_for"]


def bucket_for(spec, burst=None):
    """Build a TokenBucket from a rate string such as "10/s"; `burst` defaults to one second's worth of tokens."""
    rate = parse_rate(spec)
    capacity = burst if burst is not None else max(1, int(rate))
    return TokenBucket(rate, capacity)
