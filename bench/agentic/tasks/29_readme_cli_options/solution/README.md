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
| `--since` | - | only lines at or after TIME (ISO 8601) |
| `--until` | - | only lines before TIME (ISO 8601) |
| `-l`, `--level` | `info` | minimum level to show (`debug`, `info`, `warning`, `error`, `critical`) |
| `--grep`, `-g` | - | only lines matching REGEX; repeatable |
| `-v`, `--invert-match` | - | show the lines that do NOT match `--grep` |
| `-n`, `--max-lines` | `1000` | stop after N lines |
| `-C`, `--context` | `0` | also show N lines around each match |
| `--format` | `text` | output format: `text`, `json` or `csv` |
| `--tz` | `UTC` | time zone for `--since`/`--until` (`UTC`, `CET`, `EST`) |
| `--no-color` | - | disable ANSI colors |
| `-q`, `--quiet` | - | suppress the summary line on stderr |
| `--version` | - | print the version and exit |

## Examples

    python3 -m logslice.cli --since 2026-03-01T00:00:00Z -l error app.log
    python3 -m logslice.cli -g timeout -g refused --format json app.log

Run the tests with `python3 -m unittest discover -s tests`
