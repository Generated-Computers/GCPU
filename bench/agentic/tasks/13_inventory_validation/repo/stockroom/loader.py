"""Load an Inventory from a JSON file holding a list of item objects."""
import json

from .models import Inventory, Item


def load_inventory(path):
    with open(path) as f:
        records = json.load(f)
    if not isinstance(records, list):
        raise ValueError("%s: expected a JSON list" % path)
    return Inventory(Item(r["sku"], r["name"], r.get("qty", 0), r.get("unit_price", 0.0)) for r in records)


def save_inventory(inv, path):
    with open(path, "w") as f:
        json.dump([i.to_dict() for i in inv], f, indent=2)
