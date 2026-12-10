# catalog

The shop's product catalog, kept in SQLite (schema in `catalog/db.py`).

## Importing products

Purchasing sends us product lists as CSV files (usually exported from Excel):

```
python3 -m catalog.importer samples/products.csv --db catalog.db
inserted=4 updated=0 unchanged=0 skipped=0
```

Prices are stored as integer cents (`price_cents`), never as floats.

## Tests

```
python3 -m unittest discover -s tests
```
