"""Loads libfstats.so (built by `make`) from this package's directory and declares the C signatures."""
import ctypes
import os

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libfstats.so")

try:
    lib = ctypes.CDLL(_PATH)
except OSError as exc:  # pragma: no cover - only when the library was not built
    raise ImportError("cannot load %s (run `make` first): %s" % (_PATH, exc))

lib.fs_version.argtypes = []
lib.fs_version.restype = ctypes.c_char_p
