# Signup rows: validation rules (v3)

`data/signups.csv` has the header `id,username,email,birthdate,country,phone,postcode`. A row is **valid** when
every field below satisfies its rule; otherwise it must be rejected. Fields are checked exactly as they appear in the
file: nothing is trimmed and nothing is case-folded unless a rule says so. A *letter* is an ASCII letter `A-Z` or
`a-z`, a *digit* is `0-9`. The `id` column is not validated.

1. **username**: 3 to 16 characters, each a letter, a digit, `_` or `.`. The first character is a letter, the last
   character is not `.`, and there are never two `.` next to each other.
2. **email**: exactly one `@`.
   - The local part (before the `@`) has 1 to 64 characters, each a letter, a digit or one of `.` `_` `%` `+` `-`.
     It does not start or end with `.` and contains no `..`.
   - The domain (after the `@`) consists of two or more labels separated by single dots. Each label has 1 to 63
     characters, each a letter, a digit or `-`, and does not start or end with `-`. The last label (the TLD) has
     only letters and at least 2 of them.
3. **birthdate**: written `YYYY-MM-DD` (4, 2 and 2 digits) and a real date of the Gregorian calendar. Leap years
   are the years divisible by 4, except years divisible by 100 that are not divisible by 400. The year is 1900 or
   later, and the user is at least 13 years old on the reference date 2024-06-01, i.e. the birthdate is
   2011-06-01 or earlier.
4. **country**: exactly one of `US`, `CA`, `GB`, `DE`, `NL`.
5. **phone**: may be empty. Otherwise it is `+`, then the calling code of the row's country (`US` and `CA`: `1`,
   `GB`: `44`, `DE`: `49`, `NL`: `31`), then 6 to 12 digits; each of these digits may be preceded by a single space
   (so `+49 30 1234567` and `+4930123456` are fine, `+49  301234567`, `+49-30-123456` and a trailing space are
   not). Nothing else may appear.
6. **postcode**, depending on the country (letters must be uppercase):
   - `US`: 5 digits, optionally followed by `-` and 4 digits (`12345`, `12345-6789`).
   - `CA`: letter, digit, letter, one space, digit, letter, digit (`K1A 0B1`).
   - `GB`: the outward code, one space, the inward code. Outward: 1 or 2 letters, a digit, then optionally one more
     letter or digit (`M1`, `B33`, `SW1A`, `EC1V`). Inward: a digit and 2 letters (`1AA`).
   - `DE`: exactly 5 digits.
   - `NL`: 4 digits where the first is not `0`, then optionally one space, then 2 letters that are not `SA`, `SD`
     or `SS` (`1234 AB` and `1234AB` are both valid).
