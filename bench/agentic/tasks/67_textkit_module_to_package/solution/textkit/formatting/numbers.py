"""Number formatting: thousands separators, byte counts, percentages."""

__all__ = ["format_number", "human_bytes", "format_percent"]

_DECIMAL_UNITS = ("B", "KB", "MB", "GB", "TB", "PB")
_BINARY_UNITS = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")


def _trim_zeros(text):
    """'1.50' -> '1.5', '2.00' -> '2', '10' -> '10'."""
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_number(value, decimals=None, sep=","):
    """Format a number with a thousands separator.

    ints are shown with all their digits; floats with `decimals` decimals, or when decimals is None with up to two
    decimals and trailing zeros removed. format_number(1234567.891) == '1,234,567.89'.
    """
    if isinstance(value, bool):
        raise TypeError("format_number() does not accept bool")
    if isinstance(value, int) and decimals is None:
        text = "{:,}".format(value)
    else:
        text = "{:,.{}f}".format(value, 2 if decimals is None else decimals)
        if decimals is None:
            text = _trim_zeros(text)
    return text if sep == "," else text.replace(",", sep)


def human_bytes(n, binary=False):
    """Byte count for humans: 1536 -> '1.5 KB'; with binary=True 1536 -> '1.5 KiB'.

    Uses 1000-based units by default and 1024-based ones with binary=True, one decimal at most; plain bytes are shown
    as an integer ('999 B').
    """
    if n < 0:
        return "-" + human_bytes(-n, binary)
    base = 1024 if binary else 1000
    units = _BINARY_UNITS if binary else _DECIMAL_UNITS
    value = float(n)
    unit = units[0]
    for unit in units:
        if value < base or unit == units[-1]:
            break
        value /= base
    if unit == "B":
        return "%d B" % n
    return "%s %s" % (_trim_zeros("%.1f" % value), unit)


def format_percent(fraction, decimals=1):
    """0.256 -> '25.6%'; with decimals=0 -> '26%'."""
    return "%.*f%%" % (decimals, fraction * 100)
