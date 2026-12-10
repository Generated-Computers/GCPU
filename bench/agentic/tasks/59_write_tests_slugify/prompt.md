`textkit/slug.py` has no tests yet. Please write unit tests for `slugify()` and `unique_slug()` in `tests/test_slug.py` (stdlib `unittest`, so that `python3 -m unittest discover -s tests` runs them). Don't change anything in `textkit/`: the code is correct as it is, the tests are meant to catch future regressions. Cover each of these behaviours with at least one assertion:

`slugify(text, max_length=50, separator="-")`
1. Accented letters become their base letter and other non-ASCII characters are dropped: `"Crème Brûlée"` -> `"creme-brulee"`.
2. The result is lowercase.
3. Every run of characters other than ASCII letters and digits becomes a single separator, and there is no separator at either end: `"  Hello,   World!  "` -> `"hello-world"`.
4. A custom `separator` is used instead of `-`.
5. A slug longer than `max_length` is cut back to the longest run of whole words that fits; if even the first word is too long, that word is cut to `max_length` characters.
6. If nothing is left, the result is `"untitled"`.
7. `max_length < 1` raises `ValueError`.

`unique_slug(text, existing, max_length=50, separator="-")`
8. Returns the plain slug if it is not in `existing`.
9. Otherwise returns the first of `slug-2`, `slug-3`, ... that is not in `existing`.
10. The result is never longer than `max_length`: the slug is cut to make room for the suffix and a separator left at the end of the cut is removed, e.g. `unique_slug("Hello World", {"hello-world"}, max_length=11) == "hello-wor-2"` and `unique_slug("ab cd", {"ab-cd"}, max_length=5) == "ab-2"`.

The tests must pass on the current code and should fail if any of these behaviours breaks.
