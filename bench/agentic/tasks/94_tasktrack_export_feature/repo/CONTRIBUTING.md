# Contributing to tasktrack

Keep it small: standard library only, Python 3.8+, and every change comes with tests.

## Adding a command

Every sub-command follows the same pattern. Please do all of these steps in the same change:

1. Create `tasktrack/commands/<name>.py` with a module docstring (it becomes the `--help` description),
   `NAME`, `HELP` (one line for the command list), `configure(parser)` (adds the argparse options) and
   `run(args, store, out)`, which writes its normal output to `out` and returns the exit code. Use
   `store.select(status)` to get tasks in id order. Usage errors (bad option values) are left to argparse.
2. Register the module in `COMMANDS` in `tasktrack/commands/__init__.py`.
3. Add `tests/test_<name>.py` with unittest tests based on `helpers.StoreCase`: cover the normal output, each
   option and the error cases.
4. Document the command in `docs/commands.md`: a `## <name>` section (in the order of `COMMANDS`) with a
   one-line description, a `Usage:` line, an options table with every option, and an example.
5. Add a bullet for it to `CHANGELOG.md` under `## [Unreleased]`, in the `### Added` subsection (create the
   subsection if it does not exist yet).

## Running the tests

    python3 -m unittest discover -s tests -q
