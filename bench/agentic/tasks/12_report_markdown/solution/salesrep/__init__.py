"""salesrep: summarise sales CSV files."""
from .data import load_sales
from .formatters import FORMATTERS, format_csv, format_markdown, format_text
from .summary import summarize

__all__ = ["FORMATTERS", "format_csv", "format_markdown", "format_text", "load_sales", "summarize"]
