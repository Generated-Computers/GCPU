"""fastats: statistics on sequences of numbers, computed by a small C library (csrc/) through ctypes.

Build the library with `make` before importing the package.
"""
import ctypes

from ._lib import lib

__all__ = ["mean", "version"]


def _as_array(data):
    """Copy an iterable of numbers into a C double array; returns (array, length)."""
    values = [float(x) for x in data]
    return (ctypes.c_double * len(values))(*values), len(values)


def version():
    """Version string of the C library."""
    return lib.fs_version().decode("ascii")


def mean(data):
    """Arithmetic mean of an iterable of numbers."""
    arr, n = _as_array(data)
    return lib.fs_mean(arr, n)
