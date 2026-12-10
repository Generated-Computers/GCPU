`fieldcut` (our little `cut -f` clone in this repo) is mangling real data:

- Rows with empty fields come out shifted: `printf 'a,,c\n' | ./build/fieldcut -d, -f3` prints an empty line instead of `c`, and a leading empty field (`,x,y`) isn't counted as field 1 either. `make test` already has a failing case for this in `tests/test_split.c`.
- Lines longer than 255 characters get split into several output rows. Lines of any length must work (and a last line without a trailing newline must still be processed).
- Some of our exports have rows with more than 64 fields. Only the first 64 can be selected, that's fine, but `split_fields()` doesn't respect the "at most `max` pointers are written" part of its contract.

Please fix it so `split_fields()` does exactly what the comment in `include/split.h` documents and `read_line()` does what `include/readline.h` says. Keep the function signatures and the CLI as they are; `make` and `make test` must pass.
