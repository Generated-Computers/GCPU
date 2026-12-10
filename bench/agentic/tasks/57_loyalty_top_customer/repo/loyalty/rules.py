"""Points rules (the marketing team's 2024 programme)."""

# points multiplier per product category; unknown categories count 1x
CATEGORY_MULTIPLIER = {"books": 2, "garden": 3, "groceries": 1, "electronics": 1, "toys": 2}

SILVER = 500
GOLD = 2000


def points_for(purchase):
    """Points for one purchase.

    One point per full euro of the amount, times the category multiplier; purchases made on a Saturday or
    Sunday earn 50% extra (rounded down). Returns (negative amounts) take the same number of points away."""
    euros = abs(purchase.cents) // 100
    pts = euros * CATEGORY_MULTIPLIER.get(purchase.category, 1)
    if purchase.date.weekday() >= 5:
        pts += pts // 2
    return pts if purchase.cents >= 0 else -pts


def tier(points):
    """'gold' from 2000 points, 'silver' from 500, else 'basic'."""
    if points >= GOLD:
        return "gold"
    if points >= SILVER:
        return "silver"
    return "basic"
