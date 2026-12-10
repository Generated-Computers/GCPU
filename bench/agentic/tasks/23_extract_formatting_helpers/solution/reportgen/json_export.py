"""JSON reports."""
import json

from .formatting import format_money, slugify
from .models import grand_total, line_total


def export_json(items, title="report"):
    doc = {
        "id": slugify(title),
        "title": title,
        "items": [
            {"name": it.name, "unit": format_money(it.cents), "qty": it.qty, "total": format_money(line_total(it))}
            for it in items
        ],
        "total": format_money(grand_total(items)),
    }
    return json.dumps(doc, indent=2, sort_keys=True)
