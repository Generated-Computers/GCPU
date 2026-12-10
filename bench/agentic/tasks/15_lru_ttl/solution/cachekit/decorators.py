"""Memoizing decorator backed by LRUCache."""
import functools
import time

from .lru import LRUCache

_MISSING = object()
_KWMARK = object()


def _make_key(args, kwargs):
    if not kwargs:
        return args
    return args + (_KWMARK,) + tuple(sorted(kwargs.items()))


def lru_cached(capacity=128, ttl=None, clock=time.monotonic):
    """Memoize a function with hashable arguments.

    The wrapper exposes `.cache`, `.cache_clear()` and `.cache_invalidate(*args, **kwargs)`."""
    def deco(fn):
        cache = LRUCache(capacity, ttl=ttl, clock=clock)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = _make_key(args, kwargs)
            value = cache.get(key, _MISSING)
            if value is _MISSING:
                value = fn(*args, **kwargs)
                cache.put(key, value)
            return value

        wrapper.cache = cache
        wrapper.cache_clear = cache.clear
        wrapper.cache_invalidate = lambda *args, **kwargs: cache.invalidate(_make_key(args, kwargs))
        return wrapper
    return deco
