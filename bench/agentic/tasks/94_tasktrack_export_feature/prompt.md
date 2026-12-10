I'd like an `export` command in tasktrack so I can get my tasks into a spreadsheet or another tool:
`tasktrack export --format csv|json [--status open|done|all] [--output FILE]`. `--format` is required, `--status` defaults to `all`, and unknown values for `--format` or `--status` should be rejected by argparse (exit code 2). Without `--output` the export goes to stdout; with `--output FILE` it is written to that file and nothing is printed.

CSV: the header `id,title,status,due,tags`, then one row per task sorted by id, with the tags joined by `;` (in their stored order), an empty field when a task has no due date, and proper CSV quoting for titles containing commas or quotes (Python's csv module is fine). JSON: an array of objects with exactly the keys `id`, `title`, `status`, `due` (`null` if there is none) and `tags` (a list), also sorted by id.

Please follow the checklist for new commands in CONTRIBUTING.md (registration, `tests/test_export.py`, the docs section and the changelog entry).
