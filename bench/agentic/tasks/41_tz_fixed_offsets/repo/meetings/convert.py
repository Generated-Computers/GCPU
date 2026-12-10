"""Expressing instants in another fixed offset."""
from .offsets import as_timezone


def to_offset(dt, offset):
    """The same instant as the aware datetime `dt`, expressed in `offset` (string or timezone)."""
    if dt.tzinfo is None:
        raise ValueError("naive datetime: %r" % (dt,))
    return dt.replace(tzinfo=as_timezone(offset))
