# logslice

Slice and filter log files by time, level and text.

Log lines look like `2026-03-01T12:00:00Z WARNING disk almost full`: an ISO 8601
timestamp, a level (`debug`, `info`, `warning`, `error`, `critical`) and a message.

## Usage

    python3 -m logslice.cli [OPTIONS] FILE [FILE ...]

Use `-` as FILE to read stdin.

## Options

| Option | Default | Description |
|--------|---------|-------------|
| `--since` | - | only lines at or after TIME |
| `--until` | - | only lines before TIME |
| `--level` | `warning` | minimum level |
| `-g`, `--grep` | - | only lines matching REGEX |
| `--limit` | `500` | stop after N lines |
| `--format` | `text` | `text` or `json` |
| `--no-color` | - | disable colors |
| `--version` | - | print the version and exit |

## Examples

    python3 -m logslice.cli --since 2026-03-01T00:00:00Z -l error app.log
    python3 -m logslice.cli -g timeout -g refused --format json app.log

Run the tests with `python3 -m unittest discover -s tests`
