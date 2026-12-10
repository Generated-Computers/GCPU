# fastats

Statistics on sequences of numbers. The number crunching happens in a small C library (`csrc/fstats.c`); the
`fastats` Python package loads it with `ctypes`.

## Build and test

```
make          # builds fastats/libfstats.so
make test     # builds, then runs the unit tests in tests/
```

Requires a C compiler and Python 3.8+. No third-party Python packages.

## Python API

All functions accept any iterable of numbers (list, tuple, range, generator, ...).

```python
import fastats

fastats.version()                          # version of the C library, e.g. "0.3.0"
fastats.mean([1, 2, 3, 4])                 # 2.5; ValueError for empty input
fastats.quantile([3, 1, 2, 4], 0.5)        # 2.5 (linear interpolation); ValueError for empty data or q outside [0, 1]
fastats.histogram([0, 1, 2, 9], 0, 10, 5)  # [2, 1, 0, 0, 1]; ValueError unless bins >= 1 and lo < hi
```

## Layout

- `csrc/fstats.h`, `csrc/fstats.c` — the C library (see the header for the exact contract of each function)
- `fastats/_lib.py` — loads `libfstats.so` and declares the C function signatures for ctypes
- `fastats/__init__.py` — the Python API
- `tests/` — unit tests (`python3 -m unittest discover -s tests`)
