#include "fstats.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FSTATS_VERSION "0.3.0"

const char *fs_version(void)
{
    return FSTATS_VERSION;
}

double fs_mean(const double *xs, size_t n)
{
    if (n == 0)
        return NAN;
    /* Kahan summation keeps long inputs accurate. */
    double sum = 0.0, c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double y = xs[i] - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum / (double)n;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int fs_quantile(const double *xs, size_t n, double q, double *out)
{
    if (n == 0 || isnan(q) || q < 0.0 || q > 1.0)
        return -1;
    double *v = malloc(n * sizeof *v);
    if (!v)
        return -1;
    memcpy(v, xs, n * sizeof *v);
    qsort(v, n, sizeof *v, cmp_double);
    double h = (double)(n - 1) * q;
    size_t i = (size_t)floor(h);
    double r = v[i];
    if (i + 1 < n)
        r += (h - (double)i) * (v[i + 1] - v[i]);
    free(v);
    *out = r;
    return 0;
}

int fs_histogram(const double *xs, size_t n, double lo, double hi, size_t nbins, uint64_t *counts)
{
    if (nbins == 0 || !(lo < hi))
        return -1;
    for (size_t k = 0; k < nbins; k++)
        counts[k] = 0;
    double width = (hi - lo) / (double)nbins;
    for (size_t i = 0; i < n; i++) {
        double x = xs[i];
        if (!(x >= lo && x <= hi))
            continue;
        size_t k = x == hi ? nbins - 1 : (size_t)((x - lo) / width);
        if (k >= nbins)
            k = nbins - 1;
        counts[k]++;
    }
    return 0;
}
