The monthly sales report from `salesrep` is wrong and finance noticed. For January 2026 on the sample data (`python3 -m salesrep shop.db 2026-01`):

- Customers who didn't buy anything that month are missing completely. Every customer should be listed, with 0 orders and a total of 0.00 if they had no (non-cancelled) orders in the month.
- Orders placed on the last day of the month aren't counted at all. Birch & Co's order from 2026-01-31 at 14:05 is missing from both the customer report and the `--regions` summary.

Please fix the queries in `salesrep/report.py` so that `monthly_report` and `region_totals` do what their docstrings say, for any month of any year. `tests/test_report.py` has the expected numbers for the sample data. Don't change the output format of the CLI.
