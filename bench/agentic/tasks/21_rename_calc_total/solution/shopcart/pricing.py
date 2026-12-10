"""Price calculations. All amounts are integer cents."""
import warnings

TAX_RATES = {"US": 0.07, "DE": 0.19, "UK": 0.20, "JP": 0.10}


def subtotal(items):
    """Sum of unit_price * qty over (name, unit_price, qty) tuples."""
    return sum(price * qty for _name, price, qty in items)


def apply_discount(amount, percent):
    """Amount minus `percent` percent, rounded down to whole cents."""
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return amount * (100 - percent) // 100


def compute_total(items, region="US", discount=0):
    """Total in cents: subtotal, minus the percentage discount, plus regional tax."""
    if region not in TAX_RATES:
        raise KeyError("unknown region: %s" % region)
    net = apply_discount(subtotal(items), discount)
    tax = int(net * TAX_RATES[region] + 0.5)
    return net + tax


def calc_total(*args, **kwargs):
    """Deprecated alias of compute_total()."""
    warnings.warn("calc_total() is deprecated; use compute_total() instead",
                  DeprecationWarning, stacklevel=2)
    return compute_total(*args, **kwargs)
