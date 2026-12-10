"""JSON reports."""
import json
import re

from .models import grand_total, line_total


def _money(cents):
    return "${:,.2f}".format(cents / 100.0)


def _slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def export_json(items, title="report"):
    doc = {
        "id": _slugify(title),
        "title": title,
        "items": [
            {"name": it.name, "unit": _money(it.cents), "qty": it.qty, "total": _money(line_total(it))}
            for it in items
        ],
        "total": _money(grand_total(items)),
    }
    return json.dumps(doc, indent=2, sort_keys=True)
