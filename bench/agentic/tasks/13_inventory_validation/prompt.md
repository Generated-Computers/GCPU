`stockroom` currently accepts garbage: `Item("abc", "", -5, "free")` works and `Inventory.remove()` happily drives stock negative. Please add input validation with these exact exceptions:

- `Item(...)`: `sku` must be a string of three uppercase ASCII letters, a dash and four digits (like `ABC-0001`), else `ValueError("invalid sku: " + repr(sku))`; `name` must be a string that is not empty or whitespace-only, else `ValueError("name must not be empty")`; `qty` must be an `int` (a `bool` is not accepted), else `TypeError("qty must be an int")`, and negative qty raises `ValueError("qty must be >= 0")`; `unit_price` must be an `int` or `float` (not `bool`), else `TypeError("unit_price must be a number")`, and a negative price raises `ValueError("unit_price must be >= 0")`.
- `Inventory.restock(sku, n)` and `Inventory.remove(sku, n)`: `n` must be an `int` (not `bool`) >= 1, else `ValueError("n must be a positive int")`.
- `Inventory.remove(sku, n)` with `n` larger than the current qty raises `ValueError("not enough stock for <sku>: have <qty>, need <n>")` (e.g. `not enough stock for BOL-0042: have 3, need 5`) and leaves the stock unchanged.

Unknown SKUs keep raising `KeyError` as before, and `load_inventory` should raise the same errors for bad records.
