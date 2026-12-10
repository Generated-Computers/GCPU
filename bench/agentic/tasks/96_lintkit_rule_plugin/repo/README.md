# lintkit

A small, plugin-based linter for text files (source code, docs, configs).

    python3 -m lintkit [--select CODES] FILE...     # one `path:line:col: CODE message` line per finding
    python3 -m lintkit --list-rules                 # `CODE name: summary` per rule

Exit status: 1 if anything was found, 0 if not, 2 on usage errors. `--select LK001,LK003` runs only those rules.
The rules are documented in [docs/rules/](docs/rules/README.md). To write a new one, see CONTRIBUTING.md.

Python API: `lintkit.lint_text(text, path="<text>", select=None)` and `lintkit.lint_file(path, select=None)`
return a sorted list of `Finding(path, line, col, code, message)`.
