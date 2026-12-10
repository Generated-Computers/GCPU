The ACME invoice comes out wrong:

```
$ python3 -m billing invoice data/acme.json
Invoice ACME-2024-017 (ACME Corp)
  3 x Turbine housing @ 411,522.63 = 1,234,570.00
  12 x Install crew (days) @ 1,450.00 = 17,400.00
  1 x Freight @ 3,875.50 = 3,875.50
Subtotal: 1,255,850.00
Discount 2%: -25,117.00
Tax 19%: 233,839.00
Total: 1,464,570.00
```

3 x 411,522.63 is 1,234,567.89, so the first line is already wrong, and everything below it is off too. The correct numbers are subtotal 1,255,843.39, discount -25,116.87, tax 233,838.04 and total 1,464,564.56. And the small one is wrong as well: `python3 -m billing invoice data/inv3.json` prints `Tax 5%: 0.12` and `Total: 2.62`, but 5% of 2.50 is 0.125, which we round up to 0.13 (total 2.63), as the README says. `data/fleet.json` is correct right now, so it has to stay exactly as it is. Please fix.
