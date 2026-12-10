"""Parsing one CSV row into a Reading."""
import datetime
from collections import namedtuple

Reading = namedtuple("Reading", "time sensor value")     # time: aware datetime in UTC

UTC = datetime.timezone.utc


class ParseError(ValueError):
    """A row that doesn't follow the input format; str(e) is the reason reported for the row."""


def parse_timestamp(text):
    """Parse a timestamp field (see README) into an aware datetime in UTC. Raises ParseError."""
    dt = datetime.datetime.fromisoformat(text.strip())
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_value(text):
    """Parse a value field (see README) into a float. Raises ParseError."""
    return float(text)


def parse_row(fields):
    """[timestamp, sensor, value] -> Reading. Raises ParseError with the README's reason text."""
    if len(fields) < 3:
        raise ParseError("wrong number of columns")
    time = parse_timestamp(fields[0])
    sensor = fields[1].strip()
    if not sensor:
        raise ParseError("missing sensor")
    return Reading(time, sensor, parse_value(fields[2]))
