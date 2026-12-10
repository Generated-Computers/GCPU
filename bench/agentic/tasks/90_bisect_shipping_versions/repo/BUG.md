# Bug report #231: wrong express quote

Reported by a reseller (they don't remember which release they run):

> A 2.7 kg express parcel to zone B, insured for 250.00, was quoted 26.06. Your price list says otherwise.

Reproduction:

```python
from shipping import quote
print(quote("2.7", "B", express=True, insured_value="250"))
```

Correct result according to RULES.md:

- base + weight: 7.50 + 4 started half-kilos x 1.80 = 14.70
- express: + 7.35 = 22.05
- insurance: + 1.5% of 150.00 = 2.25 -> 24.30
- fuel: + 8% = 26.244
- rounded: **26.24**

So the reproduction must print `26.24`.
