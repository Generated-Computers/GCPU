# bugbox

A tiny issue tracker for small projects. Issues live in a JSON-lines file
(`data/issues.jsonl` by default; override with `--db FILE` or the `BUGBOX_DB` environment
variable), one issue per line, so the file diffs nicely in git.

## Usage

    python3 -m bugbox [--db FILE] COMMAND [options]

| command | options | what it does |
|---|---|---|
| `create TITLE` | `--assignee NAME`, `--label LABEL` (repeatable), `--priority P` (default `normal`) | open a new issue, prints `created #N` |
| `list` | `--status open\|closed\|all` (default `open`), `--assignee NAME`, `--label LABEL`, `--priority P`, `--sort id\|title\|priority` (default `id`; `priority` lists urgent, high, normal, low, ties by id), `--json` | table of matching issues (or one JSON object per line with `--json`) |
| `show ID` | | all fields of one issue |
| `edit ID` | `--title T`, `--assignee NAME`, `--unassign`, `--add-label L`, `--remove-label L`, `--priority P` | change only the given fields |
| `close ID` / `reopen ID` | | set the status |

Priorities are `low`, `normal`, `high` and `urgent`; issues created without `--priority` (and
records written by older versions) are `normal`.

Example:

    $ python3 -m bugbox list
    ID  STATUS  PRIORITY  ASSIGNEE  LABELS           TITLE
    --  ------  --------  --------  ---------------  ------------------------------------
    3   open    normal    -         bug, validation  Titles with tabs are stored verbatim
    4   open    normal    lee       docs             Document the BUGBOX_DB variable
    5   open    normal    dana      feature          Support priorities

    $ python3 -m bugbox show 4
    #4 Document the BUGBOX_DB variable
    Status: open
    Priority: normal
    Assignee: lee
    Labels: docs

## Errors

Invalid input prints `error: <message>` to stderr and exits with status 2, e.g.
`error: invalid status 'done' (expected one of: open, closed, all)`; nothing is written. An
unknown issue id or an unreadable database exits with status 1.

## Record format

    {"id": 4, "title": "Document the BUGBOX_DB variable", "status": "open", "priority": "normal", "assignee": "lee", "labels": ["docs"]}

Older files may lack optional keys (`status`, `priority`, `assignee`, `labels`); they get their defaults
when loaded.

## Development

    python3 -m unittest discover -s tests

Code layout: `bugbox/models.py` (the Issue record), `storage.py` (the JSONL file),
`validation.py` (input checks and the error message format), `table.py`, `cli.py`, and one module
per subcommand in `bugbox/commands/`.
