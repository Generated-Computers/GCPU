# billing

Renders invoices from JSON files.

```
python3 -m billing invoice data/acme.json
```

## Amounts

* All amounts are `decimal.Decimal`. Numbers in the JSON files (and floats passed to the API) are taken exactly
  as written: `1.005` means 1.005, not the nearest binary float.
* Rounding to cents is commercial rounding: halves are rounded away from zero (`0.125` -> `0.13`,
  `-0.125` -> `-0.13`).
* Invoices can be large (we bill industrial equipment): amounts up to 999,999,999,999.99 must be exact.

## Invoice rules

* line total = qty x unit price, rounded to cents
* subtotal = sum of the line totals
* discount = subtotal x discount% / 100, rounded to cents (0 when there is no discount)
* tax = (subtotal - discount) x tax% / 100, rounded to cents
* total = subtotal - discount + tax

## Invoice file

```json
{"number": "INV-3", "customer": "Corner Shop", "tax_percent": 5, "discount_percent": 0,
 "lines": [{"description": "Label roll", "qty": 1, "unit_price": 2.50}]}
```
