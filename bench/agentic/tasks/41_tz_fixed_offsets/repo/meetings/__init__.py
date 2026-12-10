"""Meetings in fixed UTC offsets (see README.md)."""
from .agenda import agenda
from .convert import to_offset
from .fmt import format_dt
from .model import Meeting
from .offsets import format_offset, parse_offset
from .parse import parse_line, read_meetings

__all__ = ["Meeting", "agenda", "format_dt", "format_offset", "parse_line", "parse_offset", "read_meetings",
           "to_offset"]
