# shopcart API

## Pricing (`shopcart.pricing`)

| Function | Description |
|----------|-------------|
| `subtotal(items)` | Sum of `unit_price * qty` over `(name, unit_price, qty)` tuples. |
| `apply_discount(amount, percent)` | Amount minus `percent`% (rounded down to whole cents). |
| `compute_total(items, region="US", discount=0)` | Subtotal, minus the discount, plus regional tax. |

`TAX_RATES` maps region codes (`US`, `DE`, `UK`, `JP`) to tax rates. Unknown
regions raise `KeyError`.

## Cart (`shopcart.cart`)

`Cart(region="US")` collects items with `add(name, unit_price, qty=1)`.
`Cart.total()` is `compute_total(cart.items, cart.region, cart.discount)`.

## Checkout and receipts

* `checkout(cart, balance)` charges `compute_total(...)` for the cart against a balance
  and returns `(charged, remaining)`; raises `PaymentError` when funds are short.
* `render_receipt(cart)` returns a printable receipt whose last line is the total.
