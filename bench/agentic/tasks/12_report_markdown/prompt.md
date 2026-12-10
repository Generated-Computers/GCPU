Please add a `markdown` output format to salesrep, so `python3 -m salesrep data/sample.csv --format markdown` prints a Markdown table. Implement it as `format_markdown(summary, by)` in `salesrep/formatters.py` like the other formatters, register it in `FORMATTERS` under `"markdown"`, and export it from the `salesrep` package. The exact output (the string ends with a newline) for `--by region --top 2` must be:

```
| region | units | revenue |
| --- | ---: | ---: |
| South | 9 | 215.50 |
| North | 14 | 183.97 |
| **Total** | 23 | 399.47 |
```

The first header cell is the grouping column (`region` or `product`), revenue always has two decimals, and a `|` inside a group name must be written as `\|`. With no groups the table is just the header, the separator and `| **Total** | 0 | 0.00 |`.
