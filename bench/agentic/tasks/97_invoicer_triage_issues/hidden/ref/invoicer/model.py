"""Data model: an invoice is a few header fields plus a list of line items."""
from dataclasses import dataclass, field
from decimal import Decimal
from typing import List, Optional


@dataclass
class LineItem:
    description: str
    qty: Decimal
    unit_price: Decimal
    discount_pct: Decimal = Decimal("0")   # 10 means 10 % off this line
    exempt: bool = False                   # no tax on this line
    line_no: Optional[int] = None          # where it came from in the input


@dataclass
class Invoice:
    number: str = ""
    customer: str = ""
    date: str = ""
    currency: str = "EUR"
    tax_rate: Decimal = Decimal("0")       # 0.19 for 19 %
    items: List[LineItem] = field(default_factory=list)
