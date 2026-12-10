/* fstats: small, fast statistics kernels used by the `fastats` Python package (loaded with ctypes). */
#ifndef FSTATS_H
#define FSTATS_H

#include <stddef.h>
#include <stdint.h>

/* Library version, e.g. "0.3.0". */
const char *fs_version(void);

/* Arithmetic mean of xs[0..n-1]. Returns NAN when n == 0. */
double fs_mean(const double *xs, size_t n);

/* q-quantile of xs[0..n-1] (0 <= q <= 1), with linear interpolation between the closest ranks (the same as numpy's
 * default method): with the values sorted ascending as v[0..n-1], h = (n - 1) * q, i = floor(h),
 * result = v[i] + (h - i) * (v[i + 1] - v[i])   (just v[i] when i == n - 1).
 * xs itself is not modified. Stores the result in *out and returns 0. Returns -1 (and leaves *out untouched) when
 * n == 0, or q is NaN, < 0 or > 1, or memory cannot be allocated. */
int fs_quantile(const double *xs, size_t n, double q, double *out);

/* Histogram of xs[0..n-1] over [lo, hi] split into nbins equal-width bins: bin k covers
 * [lo + k * w, lo + (k + 1) * w) with w = (hi - lo) / nbins, except that x == hi is counted in the last bin.
 * Values below lo, above hi, and NaNs are ignored. Sets counts[0..nbins-1] (zeroing them first) and returns 0.
 * Returns -1 (and leaves counts untouched) when nbins == 0 or when lo < hi does not hold. */
int fs_histogram(const double *xs, size_t n, double lo, double hi, size_t nbins, uint64_t *counts);

#endif
