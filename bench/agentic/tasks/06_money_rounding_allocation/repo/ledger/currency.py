"""ISO 4217 minor units for the currencies we deal in."""

MINOR_UNITS = {
    "USD": 2,
    "EUR": 2,
    "GBP": 2,
    "CHF": 2,
    "SEK": 2,
    "JPY": 0,
    "KRW": 0,
    "KWD": 3,
    "BHD": 3,
}


class UnknownCurrency(KeyError):
    pass


def minor_units(code):
    """Number of decimal places of the currency's minor unit (2 for USD cents, 0 for JPY)."""
    try:
        return MINOR_UNITS[code]
    except KeyError:
        raise UnknownCurrency(code)
