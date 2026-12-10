# fieldcut

A tiny `cut -f` look-alike: prints selected fields of every input line.

```
usage: fieldcut [-d DELIM] -f LIST [FILE]
  -d DELIM  field delimiter, one character (default: TAB)
  -f LIST   comma-separated field numbers to print, 1..64 (e.g. 1,3)
  -h        show this help
```

Fields are printed in the order given by `-f`, joined by the delimiter. A field number past the end of a
row prints as an empty field, so every output line has the same number of columns. Empty input fields are
real fields: `a,,c` has three fields and field 3 is `c`.

Only the first 64 fields of a row can be selected; a row may have more fields than that.

## Build and test

```
make          # builds build/fieldcut
make test     # unit tests (tests/test_split.c) + CLI cases (tests/cases/)
```

## Layout

- `src/main.c` - option parsing and the main loop
- `src/split.c`, `include/split.h` - `split_fields()`
- `src/readline.c`, `include/readline.h` - `read_line()`
