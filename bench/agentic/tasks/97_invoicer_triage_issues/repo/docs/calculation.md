# How invoices are calculated

All arithmetic uses `decimal.Decimal`; rounding is always half-up to whole cents
(0.005 -> 0.01).

1. **Line amount** = quantity x unit price, minus the line discount, rounded to cents.
2. **Subtotal** = the sum of all line amounts (exempt lines included).
3. **Tax** = tax rate x the sum of the amounts of the non-exempt lines. The tax is computed on
   that sum and rounded **once**, at the end - never per line.
4. **Total** = subtotal + tax.

Example (tax 8.25 %): lines of 3.45, 0.85 and 6.20 give a subtotal of 10.50 and a tax of
8.25 % x 10.50 = 0.86625, rounded to 0.87; the total is 11.37.
