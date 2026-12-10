# Changelog

All notable changes to tasktrack are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `export` command: export tasks as CSV or JSON (`--format`, `--status`, `--output`).

### Fixed
- `done` reports unknown ids on stderr and carries on with the other ids instead of crashing.

## [0.4.0] - 2024-02-10

### Added
- `stats` command with open, done and overdue counts.
- `--today` option for `stats`.

### Changed
- `list` shows only open tasks by default; use `--status all` to see everything.

## [0.3.0] - 2024-01-05

### Added
- Tags: `add --tag TAG` (repeatable) and `list --tag TAG`.
- `TASKTRACK_STORE` environment variable.

## [0.2.0] - 2023-12-01

### Added
- Due dates (`add --due YYYY-MM-DD`).
