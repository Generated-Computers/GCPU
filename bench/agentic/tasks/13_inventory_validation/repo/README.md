# stockroom

A minimal in-memory stock keeping library.

```python
from stockroom import Inventory, Item, load_inventory

inv = load_inventory("data/stock.json")
inv.remove("BOL-0042", 3)
inv.add(Item("NUT-0007", "M6 nut", qty=500, unit_price=0.04))
print(inv.total_value(), [i.sku for i in inv.low_stock(10)])
```

* `Item(sku, name, qty=0, unit_price=0.0)`: SKUs look like `ABC-0001` (three capital letters, a dash, four digits).
* `Inventory.add(item)`, `get(sku)`, `restock(sku, n)`, `remove(sku, n)`, `total_value()`, `low_stock(threshold)`.
* `load_inventory(path)` reads a JSON list of item objects.

Run the tests with `python3 -m unittest discover -s tests`.
