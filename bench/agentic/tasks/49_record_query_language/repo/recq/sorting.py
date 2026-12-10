"""Sorting records by a field; records without the field go last."""
from .fields import MISSING, get_field


def _key(value):
    if isinstance(value, bool):
        return (1, int(value), "")
    if isinstance(value, (int, float)):
        return (0, value, "")
    return (2, 0, str(value))


def sort_records(records, field, desc=False):
    present = [r for r in records if get_field(r, field) is not MISSING]
    missing = [r for r in records if get_field(r, field) is MISSING]
    present.sort(key=lambda r: _key(get_field(r, field)), reverse=desc)
    return present + missing
