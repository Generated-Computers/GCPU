# cfgstore

Hierarchical application settings addressed by dotted paths (`db.host`, `log.level`).

```python
from cfgstore import CachedStore, Store

s = CachedStore(Store({"db": {"host": "localhost", "port": 5432}}))
s.get("db.port")            # 5432
s.section("db")             # {'host': 'localhost', 'port': 5432}
s.set("db.pool.size", 10)   # creates the 'pool' section
s.delete("db.host")
```

## Paths

A path is a dot-separated list of segments; the empty path `""` is the root. A path's *ancestors* are the
paths made of its leading segments (`db` and `""` for `db.port`), its *descendants* are the paths that
start with all of its segments (`db.port` and `db.pool.size` for `db`). Note that `dbx.host` is **not** a
descendant of `db`.

## Store

* `get(path[, default])` returns the value at `path`, or `default` when the path does not exist (without a
  default a missing path raises `KeyError`).
* `section(path)` returns the dict at `path` (`section("")` is the whole tree). It raises `KeyError` for a
  missing path and `TypeError` when the value there is not a dict.
* `set(path, value)` creates missing intermediate sections; it raises `TypeError` when an intermediate value
  is not a dict and `ValueError` for the root path.
* `delete(path)` removes the value (raises `KeyError` when missing, `ValueError` for the root path).
* Values are always copied: `set()` stores a copy of the value, and `get()` / `section()` always return
  independent copies. Modifying a dict you passed in or got back never changes the stored settings or what a
  later call returns.

## Caching

`CachedStore(store)` wraps a `Store` and memoizes `get()` and `section()` results per path. It has exactly the
same API and must behave exactly like the wrapped `Store` (same return values, same exceptions); it is just
faster for repeated reads.

* A read that is answered from the cache increments `hits`; any other read increments `misses`.
* A write (`set` / `delete`) of a path invalidates exactly the cached entries of that path, of its ancestors
  and of its descendants. All other cached entries stay valid, e.g. `set("log.level", ...)` keeps a cached
  `section("db")` and `set("db", ...)` keeps a cached `get("dbx.host")`.

## CLI

```
python3 -m cfgstore examples/settings.json get db.port
python3 -m cfgstore examples/settings.json section db
python3 -m cfgstore examples/settings.json set db.port 5433     # value is parsed as JSON if possible
```
