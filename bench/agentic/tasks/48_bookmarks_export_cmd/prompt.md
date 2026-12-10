Please add an `export` subcommand to our bookmark manager: `python3 -m bmlib export [--format json|csv|md] [--tag TAG] [-o FILE]`.

- It exports all bookmarks ordered by id, or with `--tag TAG` only the bookmarks that have that tag (normalized like everywhere else, so `--tag PYTHON` matches `python`).
- `--format json` (the default): a JSON array of objects with exactly the keys `id`, `url`, `title`, `tags`, `added`, in that order, formatted exactly like `json.dumps(items, indent=2, ensure_ascii=False)` followed by a newline.
- `--format csv`: a header line `id,url,title,tags,added`, then one row per bookmark, where `tags` are joined with `;` (e.g. `docs;python`; empty when there are none). Use standard CSV quoting like Python's `csv` module does by default (only fields containing a comma, a double quote or a line break are quoted, embedded quotes are doubled), and end every line with `\n`, not `\r\n`.
- `--format md`: the line `# Bookmarks`, an empty line, then one line per bookmark: `- [TITLE](URL)` followed by ` #TAG` for each of its tags in stored order, e.g. `- [Python docs](https://docs.python.org/3/) #docs #python`. If the title is empty, the URL is used as the title. In the title, `[` and `]` are escaped as `\[` and `\]`.
- Without `-o` the export is printed to stdout. With `-o FILE` it is written to FILE (UTF-8) instead, and stdout only gets `exported N bookmarks to FILE` (N is the number of exported bookmarks, always written as "bookmarks", FILE exactly as given).
- If `--tag` is given and no bookmark has that tag, print `error: no bookmarks with tag 'TAG'` (TAG normalized) to stderr, exit with status 1 and don't write anything (no file is created). An invalid tag gives the usual `error: invalid tag '...'` with status 1. Exporting an empty collection without `--tag` is not an error: you get `[]`, just the CSV header, or just the `# Bookmarks` line plus the empty line.

Please also document the new command in the README.
