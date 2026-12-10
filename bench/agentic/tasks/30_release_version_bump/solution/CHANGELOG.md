# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.4.0] - 2026-12-01

### Added
- `TinyQueue.peek_n(n)` returns the n smallest items without removing them.
- `maxsize` argument; `push()` raises `QueueFull` when the queue is full.

### Fixed
- `pop()` and `peek()` on an empty queue raise `QueueEmpty` instead of `IndexError`.

## [2.3.1] - 2026-10-02

### Fixed
- `len()` was off by one after `clear()`.

## [2.3.0] - 2026-08-14

### Added
- `TinyQueue.clear()`.
- Custom key functions via `TinyQueue(key=...)`.

[Unreleased]: https://github.com/example/tinyqueue/compare/v2.4.0...HEAD
[2.4.0]: https://github.com/example/tinyqueue/compare/v2.3.1...v2.4.0
[2.3.1]: https://github.com/example/tinyqueue/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/example/tinyqueue/compare/v2.2.0...v2.3.0
