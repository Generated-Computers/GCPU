The "Command reference" in README.md (between `<!-- BEGIN CLI REFERENCE -->` and `<!-- END CLI REFERENCE -->`) is hand-written and badly out of date: `lint` and `clean` are missing, `build` still documents an `--output` option that no longer exists, and so on. Please write `scripts/gen_cli_ref.py` that regenerates that section from the real argparse definitions (`devtool.cli.build_parser()`), and run it so README.md is up to date. Only the lines between the two markers may change, and don't change the `devtool` package itself.

Usage, from the repository root: `python3 scripts/gen_cli_ref.py` rewrites the section. `python3 scripts/gen_cli_ref.py --check` writes nothing; if README.md is out of date it prints `README.md CLI reference is out of date` and exits with status 1, otherwise it exits 0 (CI will run this).

Format: one block per subcommand, in the order the subcommands are registered, with one blank line between blocks. The marker lines stay on their own lines, directly before the first block and directly after the last table row. The `build` block must look exactly like this:

```
### `devtool build`

Build the site into the output directory.

| argument | description |
| --- | --- |
| `-o, --out-dir DIR` | output directory (default: `public`) |
| `-j, --jobs N` | number of parallel workers (default: `4`) |
| `--drafts` | also render pages marked as drafts |
| `--base-url BASE_URL` | URL the site will be served from |
| `--minify {none,html,all}` | what to minify (default: `html`) |
```

The rules:
- The paragraph under the heading is the subcommand's description.
- There is one table row per argument, in the order the arguments are defined. `-h/--help` is skipped.
- A positional argument is shown as its metavar, or as its dest in upper case if it has no metavar (e.g. `NAME`).
- An option shows all its option strings joined with `, `. If it takes a value, they are followed by a space and the value: `{a,b,c}` when the option has choices, otherwise its metavar, otherwise its dest in upper case.
- The description column is the help text. When the argument takes a value and its default isn't `None`, it is followed by `` (default: `X`)``. Flags that take no value (`store_true`, `store_false`, ...) never show a default.
