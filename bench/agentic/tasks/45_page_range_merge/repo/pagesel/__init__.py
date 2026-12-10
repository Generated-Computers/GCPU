"""Page-selection specs (see README.md)."""
from .ranges import canonical, format_ranges, normalize, parse_ranges
from .select import count, select

__all__ = ["canonical", "count", "format_ranges", "normalize", "parse_ranges", "select"]
