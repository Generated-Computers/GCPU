# pagekit

Split a sequence into numbered pages (1-based), plus a small CLI that pages through the lines of a file.

```python
from pagekit import Paginator, InvalidPage

p = Paginator(range(23), per_page=10)
p.num_pages                 # 3
page = p.page(3)
list(page)                  # [20, 21, 22]
page.has_next, page.start_index, page.end_index   # False, 21, 23
```

- `Paginator(items, per_page, orphans=0, allow_empty_first_page=True)`.
  `orphans`: if the last page would hold `orphans` items or fewer, they are added to the previous page instead
  (e.g. 11 items, `per_page=5`, `orphans=1` -> 2 pages of 5 and 6 items).
  An empty sequence has one empty page, or zero pages when `allow_empty_first_page=False`.
- `page(n)` raises `InvalidPage` for non-integers, `n < 1` and `n > num_pages` (page 1 of an empty
  sequence is valid when `allow_empty_first_page`). `get_page(n)` never raises: bad input gives page 1, a number
  past the end gives the last page.
- `Page`: iterable, `len()`, `number`, `has_next`, `has_previous`, `next_page_number`, `previous_page_number`,
  `start_index`/`end_index` (1-based positions of the first/last item on the page, 0 for an empty page).

CLI: `python3 -m pagekit FILE --per-page N --page P [--orphans K]` prints the lines of page P followed by a
footer like `Page 2 of 3 (items 11-20 of 23)`. A page that does not exist prints `error: ...` to stderr and exits
with status 2.

Run the tests with `python3 -m unittest discover -s tests`
