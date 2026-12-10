"""textkit: small text utilities for command line tools (tables, numbers, durations, slugs, wrapping)."""
from .formatting.durations import format_duration, parse_duration
from .formatting.numbers import format_number, human_bytes
from .formatting.tables import format_table
from .slugify import slugify
from .wrap import wrap_text

__version__ = "0.9.1"

__all__ = [
    "format_duration", "format_number", "format_table", "human_bytes", "parse_duration", "slugify", "wrap_text",
]
