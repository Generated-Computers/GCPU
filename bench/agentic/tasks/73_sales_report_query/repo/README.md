# salesrep

Monthly sales reports from the shop's SQLite database (`customers` and `orders`, see
`salesrep/db.py` for the schema).

```
python3 -m salesrep shop.db 2026-01            # per customer
python3 -m salesrep shop.db 2026-01 --regions  # per region
```

Amounts are stored in cents; order timestamps (`placed_at`) are UTC strings in the form
`YYYY-MM-DDTHH:MM:SS`. Cancelled orders never count towards a report.

## Development

```
python3 -m unittest discover -s tests
```

`fixtures/sample.sql` holds a small sample dataset used by the tests.
