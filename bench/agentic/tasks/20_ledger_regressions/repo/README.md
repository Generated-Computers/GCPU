# ledger

A tiny plain-text bookkeeping library. Amounts are integer cents; negative amounts are expenses.

Ledger files have one entry per line (blank lines and `#` comments are skipped):

```
2024-01-05 | food | -12.50 | lunch
date       | account | amount | memo (optional, may contain '|')
```

```python
import ledger
entries = ledger.load("data/sample.ledger")
print(ledger.render_report(entries))
ledger.top_expenses(entries, 3)
ledger.split(ledger.parse_amount("100.00"), 3)      # [3334, 3333, 3333]
ledger.apply_rate(ledger.parse_amount("12.50"), "0.19")
```

See the docstrings in `ledger/money.py`, `ledger/entries.py` and `ledger/report.py` for the exact behaviour.

Run the tests with `python3 -m unittest discover -s tests`.
