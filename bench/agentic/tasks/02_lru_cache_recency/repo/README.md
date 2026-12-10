# cachekit

A small in-memory LRU cache and a memoizing decorator (stdlib only).

```python
from cachekit import LRUCache, memoize

cache = LRUCache(capacity=2)
cache.put("a", 1)
cache.put("b", 2)
cache.get("a")        # -> 1, "a" is now the most recently used key
cache.put("c", 3)     # evicts "b", the least recently used key
```

## LRUCache API

- `get(key, default=None)`: return the value and mark the key as most recently used (counts a hit or a miss).
- `put(key, value)`: insert or update; the key becomes the most recently used one. Only inserting a *new* key
  into a full cache evicts the least recently used key.
- `peek(key, default=None)`: return the value without changing recency or the hit/miss counters.
- `pop(key, default=None)`, `clear()`, `keys()` (least -> most recently used), `len(cache)`, `key in cache`.
- Counters: `hits`, `misses`, `evictions`.

## memoize

`@memoize(maxsize=128)` caches a function's results by its positional and keyword arguments in an `LRUCache`
(available as `fn.cache`; `fn.cache_clear()` empties it).

Run the tests with `python3 -m unittest discover -s tests`
