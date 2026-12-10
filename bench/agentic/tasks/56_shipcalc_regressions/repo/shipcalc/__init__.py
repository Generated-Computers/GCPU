"""Parcel shipping quotes (see README.md)."""
from .discounts import volume_discount_pct
from .money import fmt, pct_of
from .parcel import Parcel, parse_parcel
from .quote import Quote, quote
from .rates import base_rate
from .surcharges import surcharge_lines
from .units import to_cm, to_grams
from .zones import zone_for

__version__ = "0.5.0"

__all__ = ["Parcel", "Quote", "base_rate", "fmt", "parse_parcel", "pct_of", "quote", "surcharge_lines", "to_cm",
           "to_grams", "volume_discount_pct", "zone_for"]
