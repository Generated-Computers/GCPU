"""Formatting helpers shared by all exporters."""
import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def format_money(cents):
    """Integer cents -> '$1,234.56'; negative amounts as '-$1.50'."""
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return "%s$%s.%02d" % (sign, "{:,}".format(cents // 100), cents % 100)


def slugify(text):
    """'Q3 Sales -- Final!' -> 'q3-sales-final'; text without letters/digits -> 'untitled'."""
    return _NON_ALNUM.sub("-", text.lower()).strip("-") or "untitled"
