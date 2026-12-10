"""Immutable money values backed by Decimal."""
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal

from .currency import minor_units


class CurrencyMismatch(ValueError):
    pass


def to_decimal(value):
    """Decimal from Decimal/int/str; floats are taken as the decimal they print as."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(repr(value))
    return Decimal(value)


class Money(object):
    __slots__ = ("amount", "currency")

    def __init__(self, amount, currency):
        self.amount = to_decimal(amount)
        self.currency = currency.upper()
        minor_units(self.currency)  # validates the code

    def __repr__(self):
        return "Money(%r, %r)" % (str(self.amount), self.currency)

    def __str__(self):
        return "%s %s" % (self.amount, self.currency)

    def __eq__(self, other):
        return isinstance(other, Money) and (self.amount, self.currency) == (other.amount, other.currency)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((self.amount, self.currency))

    def _check(self, other):
        if not isinstance(other, Money):
            raise TypeError("expected Money, got %r" % (other,))
        if other.currency != self.currency:
            raise CurrencyMismatch("%s vs %s" % (self.currency, other.currency))

    def __add__(self, other):
        self._check(other)
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other):
        self._check(other)
        return Money(self.amount - other.amount, self.currency)

    def __mul__(self, factor):
        return Money(self.amount * to_decimal(factor), self.currency)

    __rmul__ = __mul__

    def __neg__(self):
        return Money(-self.amount, self.currency)

    def __lt__(self, other):
        self._check(other)
        return self.amount < other.amount

    def is_zero(self):
        return self.amount == 0

    def round(self):
        """Round to the currency's minor unit (cents for USD, whole yen for JPY), ROUND_HALF_UP."""
        return Money(self.amount.quantize(self._unit(), rounding=ROUND_HALF_UP), self.currency)

    def _unit(self):
        """The currency's minor unit as a Decimal: Decimal('0.01') for USD, Decimal('1') for JPY."""
        return Decimal(1).scaleb(-minor_units(self.currency))

    def allocate(self, ratios):
        """Split the rounded amount into len(ratios) parts proportional to `ratios`.

        Parts are whole minor units and sum exactly to the rounded amount; leftover
        units are handed out one at a time starting with the first part.
        """
        ratios = [to_decimal(r) for r in ratios]
        if not ratios or any(r < 0 for r in ratios) or sum(ratios) == 0:
            raise ValueError("ratios must be non-negative and not all zero")
        total = self.round().amount
        unit = self._unit()
        total_ratio = sum(ratios)
        parts = [(total * r / total_ratio).quantize(unit, rounding=ROUND_FLOOR) for r in ratios]
        leftover = int((total - sum(parts)) / unit)
        for i in range(leftover):
            parts[i % len(parts)] += unit
        return [Money(p, self.currency) for p in parts]

    def split(self, n):
        """Split into n parts that differ by at most one minor unit."""
        if n < 1:
            raise ValueError("n must be >= 1")
        return self.allocate([1] * n)
