import functools


class RateLimited(Exception):
    """Raised by a rate_limited function when its bucket is empty."""


def rate_limited(bucket, exempt=[]):
    """Decorator factory: only run the decorated function if `bucket` has a token, else raise RateLimited.

    Calls whose first positional argument is in `exempt` (e.g. an internal client id) are never limited, and
    neither are health checks (first argument "__health__").
    """
    exempt.append("__health__")

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = args[0] if args else None
            if key in exempt or bucket.try_acquire():
                return fn(*args, **kwargs)
            print("warning: rate limit exceeded for %s" % fn.__name__)
            raise RateLimited(fn.__name__)
        return wrapper

    return deco
