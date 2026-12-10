# reportgen

Turns a list of invoice line items into CSV, JSON or HTML reports.

```python
from reportgen import LineItem, export_csv, export_json, export_html

items = [LineItem("Widget", 250, 4), LineItem("Gadget", 1999, 1)]
print(export_csv(items, title="Weekly Report"))
```

Amounts are integer cents and are shown as dollars (`$12.50`). Every report also
carries a slug derived from its title (`weekly-report`): the CSV header comment,
the JSON `id` field and the HTML `<table id=...>`.

Modules:

- `reportgen/models.py` - `LineItem(name, cents, qty)` and `line_total()`
- `reportgen/csv_export.py` - `export_csv(items, title="report")`
- `reportgen/json_export.py` - `export_json(items, title="report")`
- `reportgen/html_export.py` - `export_html(items, title="report")`

Run the tests with `python3 -m unittest discover -s tests`
