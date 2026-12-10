# Shipping price rules

These rules have not changed since 1.0.0 (only zone D was added in 1.3.0 and repriced in 1.8.0).
A quote for one parcel is computed in this order:

1. **Base + weight.** The zone's base price includes the first 1 kg. Every *started* half-kilo above
   1 kg costs the zone's per-half-kilo price (1.2 kg -> 1 step, 1.5 kg -> 1 step, 1.6 kg -> 2 steps).

   | zone | base | per half-kilo |
   |---|---|---|
   | A | 4.90 | 1.20 |
   | B | 7.50 | 1.80 |
   | C | 12.00 | 2.60 |
   | D | 21.50 | 4.10 |

2. **Express** adds 50% of the amount from step 1.
3. **Insurance** adds 1.5% of the part of the insured value above 100.00 (nothing if the value is 100.00 or less).
4. **Fuel surcharge**: 8% of the sum of steps 1-3 is added.
5. The result is rounded to cents (half up) only at the very end.

Parcels must weigh more than 0 kg and at most 30 kg (the limit exists since 1.2.0).
