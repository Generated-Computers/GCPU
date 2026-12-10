Our product importer (`catalog/importer.py`) is a quick hack: it crashes with `UNIQUE constraint failed` as soon as a file contains a SKU we already have, it converts prices through float (4.35 ends up as 434 cents), and it assumes the columns are always in the same order. Purchasing re-sends the full list every week, so I need it to be an idempotent upsert. Please rewrite `import_csv(conn, path, err=None)` (keep the signature, the `ImportResult` return value and the CLI) with these rules:

1. The first row is a header naming the columns `sku`, `name`, `price` and `stock`, in any order; other columns are ignored. If one of the four is missing, raise `ValueError` naming the missing column before writing anything (the CLI already turns that into `error: ...` and exit code 2). Files are UTF-8 and may start with a BOM (Excel exports do). Completely empty lines are ignored.
2. Surrounding whitespace is stripped from every value, and SKUs are upper-cased.
3. `price` is a non-negative amount with at most two decimals (`12`, `12.5`, `12.50`) and must be converted to cents exactly — no float rounding errors. `stock` is a non-negative whole number.
4. A row with a missing or empty value, an invalid price or an invalid stock is skipped: write `line N: <reason>` to `err` (N is the line number in the file, the header is line 1) and count it as skipped.
5. Rows are applied in file order, each against the current state of the database (so a SKU that appears again later in the same file is compared with what the earlier row wrote). A new SKU is inserted with version 1. If the name, price and stock are all identical to what is stored, the row counts as unchanged and nothing is written. Otherwise the row is updated and its `version` goes up by 1.
6. The whole import runs in one transaction, committed at the end.

Running the importer a second time on data that is already up to date must not modify anything; those rows are reported as unchanged.
