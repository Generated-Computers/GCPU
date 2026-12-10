"""Parcels: dimensions, girth and billable weight."""
import math
import re
from decimal import Decimal

from .units import to_cm, to_grams

VOLUMETRIC_DIVISOR = 5000      # cm^3 per kg

_SPEC = re.compile(r"^\s*([\d.]+)\s*([a-zA-Z]+)\s+([\d.]+)\s*x\s*([\d.]+)\s*x\s*([\d.]+)\s*([a-zA-Z]+)\s*$")


class Parcel(object):
    """A parcel with a weight in whole grams and three side lengths in cm (in any order).

    `length` is the longest side; `girth` is twice the sum of the two other sides. The parcel may be
    turned any way, so Parcel(w, (30, 110, 60)) and Parcel(w, (110, 60, 30)) are the same parcel."""

    def __init__(self, weight_g, dims_cm):
        if len(dims_cm) != 3:
            raise ValueError("a parcel has three dimensions")
        self.weight_g = int(weight_g)
        self.dims = tuple(Decimal(str(d)) for d in dims_cm)

    def __repr__(self):
        return "Parcel(%d g, %s cm)" % (self.weight_g, "x".join(str(d) for d in self.dims))

    @property
    def length(self):
        """The longest side in cm."""
        return max(self.dims)

    @property
    def girth(self):
        """2 x (sum of the two shorter sides) in cm."""
        a, b, _ = sorted(self.dims)
        return 2 * (a + b)

    def volumetric_g(self, divisor=VOLUMETRIC_DIVISOR):
        """Volumetric weight in grams: l*w*h (cm^3) / divisor kg, rounded up to the next whole gram."""
        a, b, c = self.dims
        return int(math.ceil(a * b * c * 1000 / divisor))

    def billable_g(self, divisor=VOLUMETRIC_DIVISOR):
        """The larger of the actual and the volumetric weight, in grams."""
        return max(self.weight_g, self.volumetric_g(divisor))


def parse_parcel(text):
    """Parse '1.2kg 30x20x10cm' or '12oz 4x6x2in' into a Parcel. Raises ValueError on bad input."""
    m = _SPEC.match(text)
    if not m:
        raise ValueError("bad parcel spec %r" % (text,))
    weight, wunit, a, b, c, lunit = m.groups()
    return Parcel(to_grams(weight, wunit), [to_cm(x, lunit) for x in (a, b, c)])
