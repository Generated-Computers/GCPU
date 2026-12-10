`fastats.mean()` is broken: `fastats.mean([1, 2, 3, 4])` returns some huge meaningless integer instead of 2.5, so `make test` fails. Please fix it; `mean()` of an empty input should raise `ValueError`.

While you're in there, two additions to the Python API:

1. `fastats.quantile(data, q)` — expose the existing C function `fs_quantile` (see `csrc/fstats.h` for its contract). It returns a float; raise `ValueError` when the C function reports an error (empty data, q outside [0, 1] or NaN).
2. `fastats.histogram(data, lo, hi, bins)` — implement the counting in C, as a new function in `csrc/fstats.c` declared in `csrc/fstats.h` with exactly this signature:
   `int fs_histogram(const double *xs, size_t n, double lo, double hi, size_t nbins, uint64_t *counts);`
   It splits [lo, hi] into `nbins` equal-width bins (bin k covers [lo + k*w, lo + (k+1)*w) with w = (hi - lo) / nbins), except that a value equal to `hi` is counted in the last bin; values below `lo`, above `hi` and NaNs are ignored. It zeroes `counts[0..nbins-1]` before counting and returns 0, or returns -1 without touching `counts` when `nbins` is 0 or `lo < hi` does not hold. The Python function returns the counts as a list of ints and raises `ValueError` if `bins < 1` or the C function returns -1.

All the Python functions should accept any iterable of numbers (lists, tuples, ranges, generators). `make` must keep building `fastats/libfstats.so`, now including `fs_histogram`.
