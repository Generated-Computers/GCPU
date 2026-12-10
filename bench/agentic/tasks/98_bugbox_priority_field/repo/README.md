# bugbox

A tiny issue tracker for small projects. Issues live in a JSON-lines file
(`data/issues.jsonl` by default; override with `--db FILE` or the `BUGBOX_DB` environment
variable), one issue per line, so the file diffs nicely in git.

## Usage

    python3 -m bugbox [--db FILE] COMMAND [options]

| command | options | what it does |
|---|---|---|
| `create TITLE` | `--assignee NAME`, `--label LABEL` (repeatable) | open a new issue, prints `created #N` |
| `list` | `--status open\|closed\|all` (default `open`), `--assignee NAME`, `--label LABEL`, `--sort id\|title` (default `id`), `--json` | table of matching issues (or one JSON object per line with `--json`) |
| `show ID` | | all fields of one issue |
| `edit ID` | `--title T`, `--assignee NAME`, `--unassign`, `--add-label L`, `--remove-label L` | change only the given fields |
| `close ID` / `reopen ID` | | set the status |

Example:

    $ python3 -m bugbox list
    ID  STATUS  ASSIGNEE  LABELS           TITLE
    --  ------  --------  ---------------  ------------------------------------
    3   open    -         bug, validation  Titles with tabs are stored verbatim
    4   open    lee       docs             Document the BUGBOX_DB variable
    5   open    dana      feature          Support priorities

    $ python3 -m bugbox show 4
    #4 Document the BUGBOX_DB variable
    Status: open
    Assignee: lee
    Labels: docs

## Errors

Invalid input prints `error: <message>` to stderr and exits with status 2, e.g.
`error: invalid status 'done' (expected one of: open, closed, all)`; nothing is written. An
unknown issue id or an unreadable database exits with status 1.

## Record format

    {"id": 4, "title": "Document the BUGBOX_DB variable", "status": "open", "assignee": "lee", "labels": ["docs"]}

Older files may lack optional keys (`status`, `assignee`, `labels`); they get their defaults
when loaded.

## Development

    python3 -m unittest discover -s tests

Code layout: `bugbox/models.py` (the Issue record), `storage.py` (the JSONL file),
`validation.py` (input checks and the error message format), `table.py`, `cli.py`, and one module
per subcommand in `bugbox/commands/`.
