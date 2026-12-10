"""Reading a whole export."""
import csv

from .parse import ParseError, parse_row


def import_csv(path):
    """Return (readings, problems) for a CSV export; problems is a list of (line number, reason)."""
    readings, problems = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)                     # header
        for lineno, fields in enumerate(reader, 1):
            if not fields:
                continue
            try:
                readings.append(parse_row(fields))
            except ParseError as e:
                problems.append((lineno, str(e)))
    return readings, problems
