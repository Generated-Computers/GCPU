# Changelog

All releases of the `shipping` module. Each release is kept unchanged in `versions/<version>/shipping.py`.

## 1.11.0
- Fix: express shipments failed after the constant rename in 1.10.0.

## 1.10.0
- Insurance is added before the fuel surcharge again (the 1.9.0 simplification changed the order).
- Rename `EXPRESS_FACTOR` to `EXPRESS_RATE` for consistency with the other rates.

## 1.9.0
- Simplify the surcharge calculation in `quote()` (readability).

## 1.8.0
- New zone D rates (base 21.50, per half-kilo 4.10).

## 1.7.0
- Docs: describe the rounding of the final price in RULES.md. No code changes besides the version.

## 1.6.0
- Fix: started half-kilos were not always charged as a full step (#212).

## 1.5.0
- Add `quote_breakdown()` for the invoice page.

## 1.4.0
- Refactor: move the step rounding into a `_round_steps()` helper. No behaviour change.

## 1.3.1
- Accept floats for `weight_kg` and `insured_value` without binary rounding artefacts.

## 1.3.0
- New zone D (international).

## 1.2.0
- Reject parcels over 30 kg.

## 1.1.0
- Zone codes are case-insensitive (`"b"` works like `"B"`).

## 1.0.0
- First release: zones A-C, express, insurance, fuel surcharge.
