# Output formats (`--format`)

All formats list the lines with the columns Description, Qty, Unit price, Discount and Amount,
followed by Subtotal, Tax and Total. Exempt lines get ` (tax exempt)` after the description.
Quantities are printed without trailing zeros, money with two decimals.

- `text` (default): aligned columns, numbers right-aligned. Descriptions are printed verbatim.
- `md`: a GitHub-flavoured Markdown table followed by a list of the totals. Every row has exactly
  the five columns of the header; cell text is escaped so that whatever a description contains,
  it renders inside its own cell.
- `csv`: RFC 4180 CSV via the `csv` module (fields with commas or quotes are quoted), one row per
  line, then `Subtotal`, `Tax ...` and `Total` rows with the amount in the last column.
  Descriptions are written verbatim.
