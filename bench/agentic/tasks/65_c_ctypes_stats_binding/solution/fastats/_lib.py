"""Loads libfstats.so (built by `make`) from this package's directory and declares the C signatures."""
import ctypes
import os

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfstats.so")

try:
    lib = ctypes.CDLL(_PATH)
except OSError as exc:  # pragma: no cover - only when the library was not built
    raise ImportError("cannot load %s (run `make` first): %s" % (_PATH, exc))

_dbl_p = ctypes.POINTER(ctypes.c_double)

lib.fs_version.argtypes = []
lib.fs_version.restype = ctypes.c_char_p

lib.fs_mean.argtypes = [_dbl_p, ctypes.c_size_t]
lib.fs_mean.restype = ctypes.c_double

lib.fs_quantile.argtypes = [_dbl_p, ctypes.c_size_t, ctypes.c_double, _dbl_p]
lib.fs_quantile.restype = ctypes.c_int

lib.fs_histogram.argtypes = [_dbl_p, ctypes.c_size_t, ctypes.c_double, ctypes.c_double, ctypes.c_size_t,
                             ctypes.POINTER(ctypes.c_uint64)]
lib.fs_histogram.restype = ctypes.c_int
