# orderdesk

A small order desk: orders with line items and VAT, discounts/quotes, plain-text invoices, stored in sqlite.

```python
from orderdesk import LineItem, Order, OrderService, OrderStore

svc = OrderService(OrderStore("orders.db"))
svc.place(Order(1, "ACME GmbH", [LineItem("BOLT-M8", "Hex bolt M8", "0.10", 500)], tax_pct=19))
print(svc.get_order(1).total())
```

Command line:

```
python -m orderdesk --db orders.db show 1
python -m orderdesk --db orders.db invoice 1 invoice-1.txt
python -m orderdesk --db orders.db customer "ACME GmbH"
python -m orderdesk --db orders.db quote 1 10
```

Tests: `python3 -m unittest discover -s tests`
