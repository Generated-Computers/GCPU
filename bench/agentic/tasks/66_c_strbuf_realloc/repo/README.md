# tmpl

A tiny template expander, plus `strbuf`, the growable string buffer it is built on.

```
make            # builds build/tmpl
make test       # unit tests for strbuf + expansion tests in tests/cases (under glibc malloc checking)
build/tmpl -D name=World -D city=Leeds letter.tmpl other.tmpl > out.txt
```

## Template syntax

| placeholder | expands to |
|---|---|
| `{{name}}` | the value given with `-D name=value` (the last `-D` for a name wins) |
| `{{name\|upper}}` | the value with ASCII letters upper-cased |
| `{{name\|quote}}` | the value in double quotes |
| `{{name\|len}}` | the length of the value in bytes |

A `{{` without a closing `}}` is copied as is. An undefined variable or unknown filter is an error (exit status 1,
nothing written to standard output). Several files are expanded in order and their output concatenated.

## Code

- `include/strbuf.h`, `src/strbuf.c` — growable NUL-terminated string buffer (read the header for the rules)
- `include/tmpl.h`, `src/tmpl.c` — the expander (`tmpl_expand`)
- `src/main.c` — the command line tool
- `tests/test_strbuf.c` — strbuf unit tests; `tests/run_tmpl.sh` + `tests/cases/` — expansion tests
