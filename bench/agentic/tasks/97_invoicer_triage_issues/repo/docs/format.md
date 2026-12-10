# Invoice file format

A UTF-8 text file. Blank lines and lines starting with `#` are ignored. Every other line is a
header line or an item line.

## Header lines

    invoice: INV-2024-031
    customer: Northwind Traders
    date: 2024-03-04          (YYYY-MM-DD)
    currency: EUR             (three capital letters; default EUR)
    tax: 19%                  (tax rate in percent; default 0%)

## Item lines

    QTY x DESCRIPTION @ UNIT_PRICE [-DISCOUNT%] [[exempt]]

- `QTY` and `UNIT_PRICE` are non-negative numbers (see below).
- `DESCRIPTION` is free text; it may contain any character, including `,`, `|` and `@`.
- `-10%` after the price takes 10 % off that line (0-100).
- `[exempt]` at the end marks a tax-exempt line (no tax is charged on it).

Examples:

    3 x Widget, blue @ 19.99
    2 x Gadget @ 5.00 -10%
    1.5 x Consulting hours @ 80.00
    1 x Shipping @ 7.90 [exempt]

## Numbers

Quantities, prices, discounts and the tax rate use `.` as the decimal point. Quantities and prices
may use `,` as a thousands separator, i.e. between groups of exactly three digits: `1,000`,
`12,500.5` and `1,299.00` are valid, `1,5`, `12,50` and `1,0000` are not (a comma is never a
decimal point). Anything that is not a valid number is an error (`ParseError`).
