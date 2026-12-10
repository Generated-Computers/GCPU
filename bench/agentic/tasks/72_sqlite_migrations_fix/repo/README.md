# shopdb

Schema and migrations of the shop's SQLite database.

```
python -m shopdb.migrate shop.db            # upgrade shop.db to the latest schema
python -m shopdb.load fixtures/shop_v1.sql /tmp/v1.db   # load a snapshot into a new database file
```

## Schema versions

The version is stored in `PRAGMA user_version`; `shopdb/migrate.py` has one function per version:

| version | change |
|---|---|
| 1 | `customers(id, name, email)`, `orders(id, customer_id -> customers ON DELETE CASCADE, total_cents, placed_at)` |
| 2 | `customers.phone`; indexes `idx_customers_phone`, `idx_orders_customer` |
| 3 | `customers` rebuilt as `(id, email NOT NULL UNIQUE, name, phone)`; emails trimmed + lower-cased, missing ones become `customer-<id>@invalid.example` |
| 4 | `orders.status` (`'paid'`, or `'refund'` for negative totals); index `idx_orders_status` |

## Guarantees of `migrate(conn)`

- Upgrading from any older version keeps all data (customer ids, names, phones, orders) and ends with the same
  schema, indexes included, as a freshly created database.
- On an up-to-date database it applies nothing (returns `[]`).
- Each migration is atomic: if it fails, the database stays exactly as it was before that migration, at the
  previous version, and the exception propagates.
- Foreign keys are enforced on the connection when `migrate()` returns.

`fixtures/` holds snapshots of the production database at versions 1 and 2.

## Tests

```
python -m unittest discover -s tests
```
