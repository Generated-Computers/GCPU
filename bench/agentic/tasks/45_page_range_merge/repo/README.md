# pagesel

Page-selection specs for the print queue, e.g. `1-3,5,8-9`.

* A spec is a comma-separated list of pages (`5`) and inclusive ranges (`1-3`). Whitespace around items is
  ignored. Pages start at 1; a range must not be reversed (`3-1` is an error).
* The **canonical** form of a spec lists the selected pages as ranges in increasing order, where overlapping
  *and adjacent* ranges are combined: `4-6,1-3` -> `1-6`, `1-10,2-3` -> `1-10`, `5,5,6` -> `5-6`.
  A range covering a single page is written as just the page: `7`.
* `select(spec, total)` returns the selected pages of a document with `total` pages (pages above `total` are
  ignored), in increasing order and without duplicates.

```
$ python3 -m pagesel "8-9, 1-3,4"
1-4,8-9
$ python3 -m pagesel "8-9, 1-3,4" --total 8
1-4,8-9
pages: 1 2 3 4 8
```
