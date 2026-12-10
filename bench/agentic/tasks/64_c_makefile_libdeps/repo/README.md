# geom

A small 2-D geometry library and a command-line tool built on it.

- `include/geom/` - public headers (`vec.h`, `poly.h`, `util.h`)
- `src/lib/` - the library, archived into `build/libgeom.a`
- `src/app/main.c` - `build/geomcalc`, reads polygon vertices from stdin and prints perimeter, area and centroid
- `tests/test_geom.c` - unit tests, built as `build/test_geom`

```
make            # build/libgeom.a and build/geomcalc
make test       # build and run build/test_geom
make clean      # remove build/
printf '0,0\n4,0\n4,3\n0,3\n' | build/geomcalc
```

Object files go to `build/obj/`.
