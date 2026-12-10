"""Exceptions raised by invoicer."""


class InvoiceError(Exception):
    """Base class for all invoicer errors."""


class ParseError(InvoiceError):
    """Malformed invoice text; ``line`` is the 1-based line number (or None)."""

    def __init__(self, message, line=None):
        self.line = line
        super().__init__("line %d: %s" % (line, message) if line else message)
