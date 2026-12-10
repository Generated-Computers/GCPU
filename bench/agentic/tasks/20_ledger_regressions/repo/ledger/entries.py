"""Ledger entries and the line format 'YYYY-MM-DD | account | amount | memo' (memo optional)."""
import re
from dataclasses import dataclass

from .money import parse_amount

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Entry:
    date: str      # YYYY-MM-DD
    account: str
    amount: int    # cents, negative = expense
    memo: str = ""


def parse_line(line):
    """Parse one ledger line. The memo is everything after the third '|' (it may contain '|' itself)."""
    parts = [p.strip() for p in line.split("|", 3)]
    if len(parts) < 3:
        raise ValueError("expected 'date | account | amount [| memo]'")
    date, account, amount = parts[:3]
    if not DATE.fullmatch(date):
        raise ValueError("bad date: %r" % date)
    if not account:
        raise ValueError("empty account")
    return Entry(date, account, parse_amount(amount), parts[3] if len(parts) > 3 else "")


def load(path):
    """Entries of a ledger file; blank lines and '#' comments are skipped. Errors name the line number."""
    entries = []
    with open(path) as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                entries.append(parse_line(line))
            except ValueError as e:
                raise ValueError("%s:%d: %s" % (path, lineno, e)) from None
    return entries
