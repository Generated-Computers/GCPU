Incremental builds of this repo are unreliable and I keep having to `make clean` to get a correct binary. What I've noticed:

1. Editing a header in `include/geom/` doesn't recompile anything. Every object file that includes the header, directly or through another header (`poly.h` includes `vec.h`), must be rebuilt, and only those: e.g. changing `vec.h` must not recompile `src/lib/util.c`, which doesn't include it.
2. After changing something in `src/lib/` (say `area.c`), `make` re-archives the library but `build/geomcalc` (and `build/test_geom`) keep running the old code.
3. `make` always runs `ar` again even when nothing changed. When the tree is up to date, `make` should have nothing to do.
4. From a clean tree, `make build/geomcalc` and `make test` fail, and `make -j16` fails now and then. Every target must work from a clean tree, also with `-j`.

Please fix the Makefile; only the Makefile, don't touch the sources. Keep the same outputs: objects in `build/obj/`, the library as `build/libgeom.a`, the binaries `build/geomcalc` and `build/test_geom`, and `make`, `make test` and `make clean` should still do what they do now.
