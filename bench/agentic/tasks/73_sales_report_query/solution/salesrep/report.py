"""Report queries for salesrep."""


def _month_bounds(year, month):
    """Half-open timestamp range [start, end) of the month, e.g. ('2026-01-01', '2026-02-01').

    placed_at values are 'YYYY-MM-DDTHH:MM:SS' strings, so comparing them as text with
    start <= placed_at < end selects exactly the orders placed in that month.
    """
    start = "%04d-%02d-01" % (year, month)
    if month == 12:
        end = "%04d-01-01" % (year + 1)
    else:
        end = "%04d-%02d-01" % (year, month + 1)
    return start, end


def monthly_report(conn, year, month):
    """Per-customer sales for one calendar month.

    Returns a list of (name, region, order_count, total_cents) tuples with one row for EVERY
    customer; customers without orders in that month get order_count 0 and total_cents 0.
    Cancelled orders are ignored. An order belongs to the month its placed_at timestamp falls in.
    Rows are sorted by total_cents (highest first), then by name.
    """
    start, end = _month_bounds(year, month)
    rows = conn.execute(
        """
        SELECT c.name, c.region, COUNT(o.id), COALESCE(SUM(o.amount_cents), 0) AS total
        FROM customers c
        LEFT JOIN orders o
          ON o.customer_id = c.id
         AND o.status != 'cancelled'
         AND o.placed_at >= ? AND o.placed_at < ?
        GROUP BY c.id
        ORDER BY total DESC, c.name
        """,
        (start, end),
    ).fetchall()
    return [tuple(r) for r in rows]


def region_totals(conn, year, month):
    """Per-region sales for one calendar month.

    Returns a list of (region, order_count, total_cents) tuples with one row per region that has
    customers (0, 0 when nothing was sold there that month). Cancelled orders are ignored and an
    order belongs to the month its placed_at timestamp falls in. Rows are sorted by region.
    """
    start, end = _month_bounds(year, month)
    rows = conn.execute(
        """
        SELECT c.region, COUNT(o.id), COALESCE(SUM(o.amount_cents), 0)
        FROM customers c
        LEFT JOIN orders o
          ON o.customer_id = c.id
         AND o.status != 'cancelled'
         AND o.placed_at >= ? AND o.placed_at < ?
        GROUP BY c.region
        ORDER BY c.region
        """,
        (start, end),
    ).fetchall()
    return [tuple(r) for r in rows]
