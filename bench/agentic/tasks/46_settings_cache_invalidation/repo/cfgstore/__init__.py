"""Hierarchical settings addressed by dotted paths (see README.md)."""
from .cache import CachedStore
from .loader import dump_json, load_json
from .paths import is_ancestor, join_path, split_path
from .store import Store

__all__ = ["CachedStore", "Store", "dump_json", "load_json", "is_ancestor", "join_path", "split_path"]
