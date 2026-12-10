"""Putting a quote together."""
from .discounts import volume_discount_pct
from .money import fmt, pct_of
from .rates import base_rate
from .surcharges import surcharge_lines
from .zones import zone_for


class Quote(object):
    def __init__(self, lines):
        self.lines = list(lines)      # [(label, cents), ...]

    @property
    def total(self):
        return sum(c for _, c in self.lines)

    def render(self):
        """One line per item and a total line: label left-aligned in 28 columns, amount right-aligned in 9."""
        out = ["%-28s%9s" % (label, fmt(cents)) for label, cents in self.lines]
        out.append("%-28s%9s" % ("total", fmt(self.total)))
        return "\n".join(out)


def quote(parcel, country, postcode="", monthly_parcels=0):
    """Quote for shipping `parcel` to (country, postcode).

    Lines: the base rate ("base (zone Z, N g)" with N the billable grams), the surcharge lines, then - if the
    customer gets a volume discount - ("volume discount P%", -pct_of(sum of the lines above, P))."""
    zone = zone_for(country, postcode)
    grams = parcel.billable_g()
    base = base_rate(zone, grams)
    lines = [("base (zone %d, %d g)" % (zone, grams), base)]
    lines.extend(surcharge_lines(parcel, zone, base))
    pct = volume_discount_pct(monthly_parcels)
    if pct:
        lines.append(("volume discount %d%%" % pct, -pct_of(sum(c for _, c in lines), pct)))
    return Quote(lines)
