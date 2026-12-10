"""Loading sales rows from CSV."""
import csv
from decimal import Decimal, InvalidOperation

COLUMNS = ("region", "product", "units", "unit_price")


def parse_rows(lines):
    """Parse CSV lines (header first) into dicts with int `units` and Decimal `unit_price`."""
    reader = csv.DictReader(lines)
    missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError("missing column(s): " + ", ".join(missing))
    rows = []
    for i, rec in enumerate(reader, start=2):
        try:
            units = int(rec["units"])
            price = Decimal(rec["unit_price"])
        except (ValueError, InvalidOperation):
            raise ValueError("line %d: bad number" % i)
        rows.append({"region": rec["region"], "product": rec["product"], "units": units, "unit_price": price})
    return rows


def load_sales(path):
    with open(path, newline="") as f:
        return parse_rows(f)
