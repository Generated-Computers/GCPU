"""Formatting of aware datetimes."""
from .offsets import format_offset


def format_dt(dt):
    """'2024-03-04 09:00 -03:30' (in the datetime's own offset)."""
    return "%s %s" % (dt.strftime("%Y-%m-%d %H:%M"), format_offset(dt.utcoffset()))


def format_hm(dt):
    return dt.strftime("%H:%M")
