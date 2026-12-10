The Makefile of wordfreq has several problems; please fix them (only the Makefile, don't change the C sources or the test script):

1. `make test` just prints "make: 'test' is up to date." and never runs the tests. It should build `build/wordfreq` if needed and run `sh test/run_tests.sh build/wordfreq`.
2. Editing `src/wordfreq.h` doesn't cause anything to be recompiled; every object that includes it must be rebuilt.
3. `make clean` leaves the object files behind; it should remove the whole `build/` directory.
4. `make install` ignores `PREFIX` and `DESTDIR`. It should install the binary as `$(DESTDIR)$(PREFIX)/bin/wordfreq` with mode 755 and the man page `docs/wordfreq.1` as `$(DESTDIR)$(PREFIX)/share/man/man1/wordfreq.1` with mode 644, creating the directories as needed, with `PREFIX` defaulting to `/usr/local` and `DESTDIR` to empty.
