"""Memoizing decorator backed by LRUCache."""
import functools

from .lru import LRUCache

_MISSING = object()
_KWMARK = object()


def _make_key(args, kwargs):
    if not kwargs:
        return args
    return args + (_KWMARK,) + tuple(sorted(kwargs.items()))


def lru_cached(capacity=128):
    """Memoize a function with hashable arguments. The wrapper exposes `.cache` and `.cache_clear()`."""
    def deco(fn):
        cache = LRUCache(capacity)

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
        return wrapper
    return deco
