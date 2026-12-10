# Changelog

## 0.4.0
- Refactor: `money.parse_amount()` and `money.format_cents()` no longer go through `decimal` (faster `load()` on
  large ledgers).
- Refactor: `money.split()` and `money.apply_rate()` simplified to plain integer/float arithmetic.
- Refactor: `report.monthly_totals()` and `report.top_expenses()` simplified (single pass / single sort).
- No behaviour changes intended.

## 0.3.2
- `entries.parse_line()` accepts `|` inside the memo.

## 0.3.0
- `report.render_report()`.
