"""Reading invoice JSON files (see README.md, section Invoice file)."""
import json

from .invoice import Invoice, Line


def invoice_from_dict(d):
    lines = [Line(x["description"], x["qty"], x["unit_price"]) for x in d["lines"]]
    return Invoice(d["number"], d.get("customer", ""), lines, d.get("tax_percent", 0), d.get("discount_percent", 0))


def load_invoice(path):
    with open(path, encoding="utf-8") as f:
        return invoice_from_dict(json.load(f))
