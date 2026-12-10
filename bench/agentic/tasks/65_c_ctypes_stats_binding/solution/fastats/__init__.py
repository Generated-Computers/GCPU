"""fastats: statistics on sequences of numbers, computed by a small C library (csrc/) through ctypes.

Build the library with `make` before importing the package.
"""
import ctypes

from ._lib import lib

__all__ = ["histogram", "mean", "quantile", "version"]


def _as_array(data):
    """Copy an iterable of numbers into a C double array; returns (array, length)."""
    values = [float(x) for x in data]
    return (ctypes.c_double * len(values))(*values), len(values)


def version():
    """Version string of the C library."""
    return lib.fs_version().decode("ascii")


def mean(data):
    """Arithmetic mean of an iterable of numbers. Raises ValueError for empty input."""
    arr, n = _as_array(data)
    if n == 0:
        raise ValueError("mean() of empty data")
    return lib.fs_mean(arr, n)


def quantile(data, q):
    """q-quantile (0 <= q <= 1) with linear interpolation. Raises ValueError for empty data or q out of range."""
    arr, n = _as_array(data)
    out = ctypes.c_double()
    if lib.fs_quantile(arr, n, float(q), ctypes.byref(out)) != 0:
        raise ValueError("quantile() needs non-empty data and 0 <= q <= 1 (got q=%r, %d values)" % (q, n))
    return out.value


def histogram(data, lo, hi, bins):
    """Counts of the values in `bins` equal-width bins over [lo, hi] (x == hi goes in the last bin; values outside
    are ignored). Returns a list of ints. Raises ValueError unless bins >= 1 and lo < hi."""
    if bins < 1:
        raise ValueError("histogram() needs bins >= 1, got %r" % (bins,))
    arr, n = _as_array(data)
    counts = (ctypes.c_uint64 * bins)()
    if lib.fs_histogram(arr, n, float(lo), float(hi), bins, counts) != 0:
        raise ValueError("histogram() needs lo < hi and bins >= 1 (got lo=%r, hi=%r, bins=%r)" % (lo, hi, bins))
    return [int(c) for c in counts]
