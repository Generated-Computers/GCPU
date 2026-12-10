A reviewer left these comments on orderdesk. Please address all six, and update the existing tests where they
check the old behaviour (float results, `None` for a missing order).

1. **Money as float** (models.py, storage.py): money must not be a float anywhere. `LineItem.unit_price` must be a
   `decimal.Decimal`; convert whatever is passed in (int, str, float or Decimal) with `Decimal(str(value))`, so `0.1`
   becomes exactly `Decimal("0.1")`. `LineItem.total()`, `Order.subtotal()`, `Order.tax()` and `Order.total()` keep
   their formulas but return Decimals rounded to cents with `ROUND_HALF_UP`: three items at 0.10 total exactly
   `Decimal("0.30")`, one item at 1.005 totals `Decimal("1.01")`, and 19% VAT on 2.50 is `Decimal("0.48")`. Orders
   saved with `OrderStore` must load back with exactly the same Decimal prices.
2. **apply_discount mutates its argument** (pricing.py): it changes the line items of the order the caller passed
   in, so `OrderService.quote()` reports the discounted total as the regular one too. Return a new `Order` (with new
   `LineItem`s, same id, customer and VAT rate) and leave the argument untouched. The discounted unit price is
   unit_price × (100 − percent) / 100, rounded to cents with ROUND_HALF_UP.
3. **SQL injection** (storage.py): `find_orders_by_customer` builds its SQL with an f-string, so a customer called
   `O'Brien` crashes it and `x' OR '1'='1` returns every order. Use query parameters.
4. **None for a missing order** (service.py, cli.py): `get_order` returns `None` and callers forget to check (the
   `invoice` command crashes with an AttributeError). Add `orderdesk/errors.py` with
   `class OrderNotFound(LookupError)` that has an `order_id` attribute and whose `str()` is `order <id> not found`,
   and make `get_order` (and therefore `quote`) raise it. In the CLI, `show`, `invoice` and `quote` with an unknown id
   must print `order <id> not found` to stderr, print nothing to stdout, and exit with status 1.
5. **Leaked file handle** (invoices.py): `write_invoice` never closes the file it opens. Use a `with` block.
6. **Duplicated money formatting** (cli.py, invoices.py): cli.py uses `%.2f` and invoices.py has its own `_money`,
   so the CLI prints `1336.22 EUR` where the invoice says `1,336.22 EUR`. Add `orderdesk/money.py` with
   `format_money(amount) -> str`: round to cents with ROUND_HALF_UP, comma as the thousands separator, two decimals,
   then ` EUR` (`Decimal("1234.5")` -> `1,234.50 EUR`, `Decimal("0.125")` -> `0.13 EUR`,
   `Decimal("-1234.567")` -> `-1,234.57 EUR`). Use it for every amount that cli.py and invoices.py print, and
   otherwise keep their output exactly as it is.
