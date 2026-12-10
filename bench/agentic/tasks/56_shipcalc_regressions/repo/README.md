# shipcalc

Parcel shipping quotes for the web shop: unit conversion, billable weight, destination zones, base rates,
surcharges and volume discounts. All money amounts are integer euro cents.

```python
import shipcalc
p = shipcalc.parse_parcel("1.2kg 30x20x10cm")
q = shipcalc.quote(p, "DE", "10115", monthly_parcels=120)
print(q.render())
print(q.total)
```

How a quote is built (see the docstrings for the exact rules):

1. **Weight** is converted to whole grams (`units.to_grams`). The **billable weight** is the larger of the actual
   weight and the volumetric weight (`length x width x height` in cm divided by 5000, in kg), see `parcel.py`.
2. The **zone** comes from `shipcalc/data/zones.csv`: the row of the destination country with the longest postcode
   prefix that matches the postcode (the empty prefix matches every postcode of that country).
3. The **base rate** comes from `shipcalc/data/rates.csv`: the first weight bracket whose `max_g` is at least the
   billable weight (upper bounds are inclusive). Heavier parcels pay the top bracket plus a per-zone amount for
   every started 500 g above it.
4. **Surcharges** (`surcharges.py`): oversize, remote area, and the fuel surcharge.
5. **Volume discount** (`discounts.py`) for business customers by monthly parcel count.

Run the tests with `python3 -m unittest discover -s tests`.
