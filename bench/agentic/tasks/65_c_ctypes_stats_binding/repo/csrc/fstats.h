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

#endif
