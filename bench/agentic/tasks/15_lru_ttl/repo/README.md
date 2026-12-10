# cachekit

A small least-recently-used cache with hit/miss statistics, plus a memoizing decorator.

```python
from cachekit import LRUCache, lru_cached

c = LRUCache(capacity=2)
c.put("a", 1); c.put("b", 2)
c.get("a")          # 1, "a" becomes most recently used
c.put("c", 3)       # evicts "b"
c.stats()           # {"hits": 1, "misses": 0, "evictions": 1, "size": 2}

@lru_cached(capacity=256)
def slow_square(x):
    return x * x
slow_square.cache.stats(); slow_square.cache_clear()
```

`in` checks and `keys()` (least to most recently used) do not change recency or statistics.

Run the tests with `python3 -m unittest discover -s tests`.
