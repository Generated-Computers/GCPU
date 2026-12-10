"""Parsing one CSV row into a Reading."""
import datetime
import re
from collections import namedtuple

Reading = namedtuple("Reading", "time sensor value")     # time: aware datetime in UTC

UTC = datetime.timezone.utc

_TIMESTAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?(Z|[+-]\d{2}:\d{2})?")
_VALUE = re.compile(r"[+-]?\d+(?:[.,]\d+)?")


class ParseError(ValueError):
    """A row that doesn't follow the input format; str(e) is the reason reported for the row."""


def parse_timestamp(text):
    """Parse a timestamp field (see README) into an aware datetime in UTC. Raises ParseError."""
    m = _TIMESTAMP.fullmatch(text.strip())
    if not m:
        raise ParseError("bad timestamp '%s'" % text)
    year, month, day, hour, minute, second, frac, offset = m.groups()
    tz = UTC
    try:
        if offset and offset != "Z":
            delta = datetime.timedelta(hours=int(offset[1:3]), minutes=int(offset[4:6]))
            tz = datetime.timezone(-delta if offset[0] == "-" else delta)
        dt = datetime.datetime(int(year), int(month), int(day), int(hour), int(minute), int(second),
                               int((frac or "0").ljust(6, "0")), tzinfo=tz)
    except ValueError:
        raise ParseError("bad timestamp '%s'" % text)
    return dt.astimezone(UTC)


def parse_value(text):
    """Parse a value field (see README) into a float. Raises ParseError."""
    clean = text.strip()
    if not _VALUE.fullmatch(clean):
        raise ParseError("bad value '%s'" % text)
    return float(clean.replace(",", "."))


def parse_row(fields):
    """[timestamp, sensor, value] -> Reading. Raises ParseError with the README's reason text."""
    if len(fields) != 3:
        raise ParseError("wrong number of columns")
    time = parse_timestamp(fields[0])
    sensor = fields[1].strip()
    if not sensor:
        raise ParseError("missing sensor")
    return Reading(time, sensor, parse_value(fields[2]))
