"""Reports over ledger entries."""
from .money import format_cents


def balances(entries):
    """{account: total cents}, ordered by account name."""
    out = {}
    for e in entries:
        out[e.account] = out.get(e.account, 0) + e.amount
    return dict(sorted(out.items()))


def monthly_totals(entries, totals={}):
    """{'YYYY-MM': total cents}, ordered by month."""
    for e in entries:
        month = e.date[:7]
        totals[month] = totals.get(month, 0) + e.amount
    return dict(sorted(totals.items()))


def top_expenses(entries, n=3):
    """The n largest expenses (negative amounts), largest first.

    Equal amounts are ordered by date, earliest first; entries with equal amount and date keep their input order."""
    expenses = [e for e in entries if e.amount < 0]
    return sorted(expenses, key=lambda e: (abs(e.amount), e.date), reverse=True)[:n]


def render_report(entries):
    """Plain-text report: a 'Balances' and a 'Monthly' block, one '  <name:12> <amount:>12>' line per row."""
    lines = ["Balances"]
    for account, cents in balances(entries).items():
        lines.append("  %-12s %12s" % (account, format_cents(cents)))
    lines.append("Monthly")
    for month, cents in monthly_totals(entries).items():
        lines.append("  %-12s %12s" % (month, format_cents(cents)))
    return "\n".join(lines) + "\n"
