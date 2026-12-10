# shopcart

A tiny shopping-cart pricing library. All amounts are integer cents.

```python
from shopcart import Cart, compute_total

cart = Cart(region="DE")
cart.add("pen", 150, qty=4)
cart.set_discount(10)
print(cart.total())                                   # 643

# or price a plain list of (name, unit_price_cents, qty) tuples
print(compute_total([("pen", 150, 4)], region="US"))     # 642
```

`compute_total(items, region="US", discount=0)` applies the percentage discount to the
subtotal and then adds the regional tax (see `TAX_RATES`), rounded to the nearest cent.

Command line:

    python3 -m shopcart.cli US pen:150:4 book:1299:1

See `docs/api.md` for the full API.

Run the tests with `python3 -m unittest discover -s tests`
