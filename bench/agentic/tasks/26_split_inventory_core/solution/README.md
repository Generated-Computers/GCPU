# invent

A small in-memory inventory: items with SKUs, prices (integer cents), stock levels,
tags and categories, plus a handful of queries.

```python
from invent import Inventory, Item, low_stock, search

inv = Inventory()
inv.add(Item("w-1", "Blue Widget", 250, qty=3, tags=["blue", "sale"], category="widgets"))
inv.take("W-1", 2)
print(inv.report())          # 1 items, value $2.50, low stock: W-1
print(search(inv, "widget"))
```

The data model lives in `invent/models.py` and the queries in `invent/queries.py`;
everything is re-exported from `invent` (`invent/core.py` is a compatibility shim).
`python3 -m invent.cli stock.json` prints a report for a JSON list of item records.

Run the tests with `python3 -m unittest discover -s tests`
