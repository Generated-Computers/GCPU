# Open issues

## #12 Quantities like "1,000" are rejected

Reported by the warehouse team. Our ERP export writes thousands separators and invoicer refuses
those files:

    $ python3 -m invoicer screws.inv
    invoicer: error: screws.inv: line 6: bad quantity '1,000'

Line 6 is `1,000 x M4 screws @ 0.02`. Prices with a separator don't work either:
`1 x Laptop @ 1,299.00` gives `bad line: '1 x Laptop @ 1,299.00'`. docs/format.md says a
thousands separator is allowed.

## #15 Tax is sometimes a cent off

Reported by accounting. With

    tax: 8.25%
    3 x Sticker pack @ 1.15
    1 x Pen @ 0.85
    2 x Notebook @ 3.10

invoicer prints `Tax 8.25%  0.86 EUR` and a total of 11.36, but 8.25 % of the 10.50 subtotal is
0.86625, so the tax should be 0.87 and the total 11.37. Most invoices come out right; we only
notice on invoices with several lines.

## #18 Markdown table breaks when a description contains "|"

`2 x HDMI cable | 2 m @ 7.50` rendered with `--format md` produces a row with six cells instead of
five, so GitHub shows "2 m" in the Qty column and shifts everything else. The text and CSV
outputs look fine.
