"""Loading and saving settings files (JSON)."""
import json

from .cache import CachedStore
from .store import Store


def load_json(path):
    """Read a JSON settings file into a CachedStore. The top-level value must be an object."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("%s: top-level value must be an object" % path)
    return CachedStore(Store(data))


def dump_json(store, path):
    """Write the whole tree of a Store/CachedStore to `path` (sorted keys, 2-space indent)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(store.to_dict(), f, indent=2, sort_keys=True)
        f.write("\n")
