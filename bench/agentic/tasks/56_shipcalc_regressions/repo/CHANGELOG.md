# Changelog

## 0.5.0
- Refactor: `units.to_grams()` uses plain float arithmetic instead of `decimal` (it is called for every line of
  the nightly batch import).
- Refactor: `Parcel` keeps the dimensions as a plain tuple; `length` / `girth` simplified.
- Refactor: `zones.zone_for()` does a single pass over the zone table instead of building a prefix index.
- Refactor: `rates.base_rate()` uses `bisect` instead of a linear scan of the brackets.
- `surcharges.surcharge_lines()` can append to an existing list of lines (new `lines` parameter).
- Refactor: volume discount tiers are a dict now (`discounts.VOLUME_TIERS`).
- No behaviour changes intended.

## 0.4.1
- Zone 5 (Scottish islands) for GB postcodes `HS` and `ZE`.

## 0.4.0
- `Quote.render()`.
