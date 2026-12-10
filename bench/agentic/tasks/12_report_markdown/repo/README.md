# salesrep

Summarise a sales CSV (`region,product,units,unit_price`) by region or by product.

```
python3 -m salesrep data/sample.csv [--by region|product] [--format text|csv] [--top N]
```

* `--by` grouping column (default `region`)
* `--format` output format (default `text`)
* `--top N` only keep the N groups with the highest revenue (the total row always covers all groups)

Groups are sorted by revenue (highest first), ties by name. Every format ends with a total row.

Library: `load_sales(path)`, `summarize(rows, by)` and one `format_<name>(summary, by)` function per output format
(registered in `salesrep.formatters.FORMATTERS`).

Run the tests with `python3 -m unittest discover -s tests`.
