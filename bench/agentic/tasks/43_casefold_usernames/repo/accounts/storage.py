"""JSON persistence of a Registry."""
import json
import os

from .registry import Registry


def save(registry, path):
    data = {"users": [{"name": u.display, "email": u.email} for u in registry]}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def load(path):
    reg = Registry()
    if not os.path.exists(path):
        return reg
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for row in data.get("users", []):
        reg.register(row["name"], row["email"])
    return reg
