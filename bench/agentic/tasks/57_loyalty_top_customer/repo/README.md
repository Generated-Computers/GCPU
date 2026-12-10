# loyalty

Loyalty points for our customer cards. The shop exports one CSV per month to `data/` (`date,customer,category,amount`,
amounts in euros, returns are negative).

Rules (2024 programme, see `loyalty/rules.py`):

* 1 point per full euro, times the category multiplier (books 2x, garden 3x, toys 2x, everything else 1x);
* purchases on a Saturday or Sunday earn 50% extra (rounded down);
* returns take the same number of points away;
* tiers: silver from 500 points, gold from 2000 points.

```
$ python3 -m loyalty points data/2024-07.csv data/2024-08.csv --top 3
customer    points  tier
...
$ python3 -m loyalty points data/*.csv --until 2024-09-30
```

`--since` / `--until` limit the purchases counted to a date range (inclusive).

Tests: `python3 -m unittest discover -s tests`.
