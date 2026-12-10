"""Unit conversion: weights to whole grams, lengths to centimetres."""
from decimal import ROUND_HALF_UP, Decimal

GRAMS_PER = {"g": Decimal("1"), "kg": Decimal("1000"), "lb": Decimal("453.59237"), "oz": Decimal("28.349523125")}
CM_PER = {"cm": Decimal("1"), "mm": Decimal("0.1"), "m": Decimal("100"), "in": Decimal("2.54")}


def _dec(value):
    """str/int/float/Decimal -> Decimal; floats are taken at their shortest repr (0.1 means 0.1)."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        return Decimal(repr(value))
    return Decimal(str(value).strip())


def to_grams(value, unit="g"):
    """Convert a weight to whole grams: the exact value rounded to the nearest gram, halves rounded up.

    `value` may be a str, int, float (taken at its shortest repr) or Decimal; `unit` is one of g, kg, lb, oz
    (case-insensitive). Examples: to_grams("1.2", "kg") == 1200, to_grams(1, "lb") == 454 (453.59237 g),
    to_grams("2.5", "g") == 3, to_grams("1.005", "kg") == 1005.
    Raises ValueError for an unknown unit or a negative weight.
    """
    factor = GRAMS_PER.get(str(unit).strip().lower())
    if factor is None:
        raise ValueError("unknown weight unit %r" % (unit,))
    grams = _dec(value) * factor
    if grams < 0:
        raise ValueError("negative weight: %r" % (value,))
    return int(grams.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def to_cm(value, unit="cm"):
    """Convert a length to centimetres (exact Decimal). Units: mm, cm, m, in (case-insensitive).

    to_cm("300", "mm") == Decimal("30"), to_cm(12, "in") == Decimal("30.48").
    Raises ValueError for an unknown unit or a negative length."""
    factor = CM_PER.get(str(unit).strip().lower())
    if factor is None:
        raise ValueError("unknown length unit %r" % (unit,))
    cm = _dec(value) * factor
    if cm < 0:
        raise ValueError("negative length: %r" % (value,))
    return cm
