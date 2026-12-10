# wordfreq

Counts word frequencies in text and prints the most common words.

    echo "the cat and the hat" | build/wordfreq -n 2
    2 the
    1 and

Words are runs of ASCII letters, compared case-insensitively. Ties are broken
alphabetically. Input is read from the files given on the command line, or from
stdin.

## Building

| Command | What it does |
|---------|--------------|
| `make` | builds `build/wordfreq` (objects go to `build/`) |
| `make test` | builds and runs `test/run_tests.sh` against the cases in `test/cases/` |
| `make install` | installs the binary and the man page `docs/wordfreq.1` |
| `make clean` | removes build output |
