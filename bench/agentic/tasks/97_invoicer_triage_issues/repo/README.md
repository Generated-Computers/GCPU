# invoicer

Turns plain-text invoices (`*.inv`) into a text, Markdown or CSV document with the line amounts,
subtotal, tax and total computed.

    python3 -m invoicer examples/sample.inv               # aligned text
    python3 -m invoicer examples/sample.inv --format md   # GitHub-flavoured Markdown
    python3 -m invoicer examples/sample.inv -f csv -o out.csv

From Python:

    from invoicer import parse_text, compute_totals, render
    inv = parse_text(text)              # raises invoicer.ParseError on malformed input
    totals = compute_totals(inv)        # .lines, .subtotal, .tax, .total (Decimals)
    print(render(inv, totals, "md"))

Docs:
- `docs/format.md` - the input format
- `docs/calculation.md` - how amounts, tax and totals are computed
- `docs/rendering.md` - the output formats

Development: `python3 -m unittest discover -s tests`. Keep `CHANGELOG.md` up to date
(see the format notes at its top). Open bugs are tracked in `ISSUES.md`.

Layout: `invoicer/parser.py` (input), `money.py` (number parsing, rounding, formatting),
`discounts.py`, `tax.py`, `totals.py`, `render/` (one module per output format plus `common.py`),
`cli.py`.
