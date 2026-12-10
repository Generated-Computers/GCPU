"""Memoizing decorator backed by LRUCache."""
import functools

from .lru import LRUCache

_MISSING = object()
_KWARGS_MARK = object()


def _make_key(args, kwargs):
    if not kwargs:
        return args
    return args + (_KWARGS_MARK,) + tuple(sorted(kwargs.items()))


def memoize(maxsize=128):
    """Cache results of the decorated function in an LRUCache of `maxsize` entries."""
    def decorator(fn):
        cache = LRUCache(maxsize)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = _make_key(args, kwargs)
            result = cache.get(key, _MISSING)
            if result is _MISSING:
                result = fn(*args, **kwargs)
                cache.put(key, result)
            return result

        wrapper.cache = cache
        wrapper.cache_clear = cache.clear
        return wrapper
    return decorator
