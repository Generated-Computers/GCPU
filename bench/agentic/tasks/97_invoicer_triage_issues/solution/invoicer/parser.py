"""Parse the plain-text invoice format described in docs/format.md."""
import re
from decimal import Decimal

from .errors import ParseError
from .model import Invoice, LineItem
from .money import parse_decimal
from .tax import parse_rate

HEADER_RE = re.compile(r"^(?P<key>[a-z]+)\s*:\s*(?P<value>.*?)\s*$")
ITEM_RE = re.compile(
    r"^(?P<qty>\S+)\s+x\s+(?P<desc>.+?)\s+@\s+(?P<price>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s+-(?P<disc>\S+)%)?(?P<exempt>\s+\[exempt\])?\s*$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def parse_text(text):
    """Parse invoice text into an Invoice. Malformed input raises ParseError."""
    inv = Invoice()
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = ITEM_RE.match(line)
        if m:
            inv.items.append(_item(m, no))
            continue
        h = HEADER_RE.match(line)
        if h and h.group("key") in _HEADERS:
            _HEADERS[h.group("key")](inv, h.group("value"), no)
            continue
        raise ParseError("bad line: %r" % line, no)
    if not inv.items:
        raise ParseError("the invoice has no items")
    return inv


def _number(text, what, no):
    try:
        return parse_decimal(text)
    except ValueError:
        raise ParseError("bad %s %r" % (what, text), no)


def _item(m, no):
    qty = _number(m.group("qty"), "quantity", no)
    price = _number(m.group("price"), "price", no)
    disc = Decimal("0")
    if m.group("disc"):
        disc = _number(m.group("disc"), "discount", no)
        if disc > 100:
            raise ParseError("bad discount %r" % m.group("disc"), no)
    return LineItem(m.group("desc"), qty, price, disc, bool(m.group("exempt")), no)


def _set_number(inv, value, no):
    inv.number = value


def _set_customer(inv, value, no):
    inv.customer = value


def _set_date(inv, value, no):
    if not DATE_RE.match(value):
        raise ParseError("bad date %r (expected YYYY-MM-DD)" % value, no)
    inv.date = value


def _set_currency(inv, value, no):
    if not CURRENCY_RE.match(value):
        raise ParseError("bad currency %r" % value, no)
    inv.currency = value


def _set_tax(inv, value, no):
    try:
        inv.tax_rate = parse_rate(value)
    except ValueError:
        raise ParseError("bad tax rate %r" % value, no)


_HEADERS = {"invoice": _set_number, "customer": _set_customer, "date": _set_date,
            "currency": _set_currency, "tax": _set_tax}
