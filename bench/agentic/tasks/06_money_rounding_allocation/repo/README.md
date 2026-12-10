# ledger

Money values and simple invoices using `decimal.Decimal` (stdlib only).

```python
from ledger import Money, Invoice

Money("2.675", "USD").round()            # Money('2.68', 'USD')
Money("100", "USD").split(3)             # [33.34, 33.33, 33.33] USD
inv = Invoice("EUR", tax_rate="0.19")
inv.add_line("widget", 3, "9.99")
inv.subtotal(), inv.tax(), inv.total()
```

- Amounts are `Decimal`; `Money(amount, currency)` accepts `Decimal`, `int`, `str` or `float` (a float is
  taken as the decimal it prints as, e.g. `0.1` -> `Decimal('0.1')`).
- `ledger/currency.py` lists each currency's minor units (USD 2, JPY 0, KWD 3, ...).
- `round()` rounds to the currency's minor unit with ROUND_HALF_UP.
- `allocate(ratios)` / `split(n)` divide the rounded amount into parts made of whole minor units that add up
  exactly to it; leftover units are handed out one at a time starting with the first part.
- `Invoice(currency, tax_rate)`: each line total (quantity x unit price) is rounded, the subtotal is their sum,
  tax = subtotal x tax_rate rounded, total = subtotal + tax. `tax_rate` may be a str, Decimal, int or float.

Run the tests with `python3 -m unittest discover -s tests`
