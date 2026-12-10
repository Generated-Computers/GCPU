"""Dotted settings paths: 'db.pool.size' <-> ['db', 'pool', 'size']; '' is the root."""


def split_path(path):
    """'db.port' -> ['db', 'port']; '' -> []. Raises ValueError for empty segments ('db..port', '.db')."""
    if path == "":
        return []
    parts = path.split(".")
    if any(p == "" for p in parts):
        raise ValueError("bad settings path %r" % path)
    return parts


def join_path(parts):
    """['db', 'port'] -> 'db.port'; [] -> ''."""
    return ".".join(parts)


def is_ancestor(a, b):
    """True if path `a` is a proper ancestor of path `b` ('' and 'db' are ancestors of 'db.port';
    'db' is not an ancestor of 'dbx.host' and no path is its own ancestor)."""
    pa, pb = split_path(a), split_path(b)
    return len(pa) < len(pb) and pb[:len(pa)] == pa


def parent_paths(path):
    """All proper ancestors of `path`, nearest first: 'db.pool.size' -> ['db.pool', 'db', '']."""
    parts = split_path(path)
    return [join_path(parts[:i]) for i in range(len(parts) - 1, -1, -1)]
