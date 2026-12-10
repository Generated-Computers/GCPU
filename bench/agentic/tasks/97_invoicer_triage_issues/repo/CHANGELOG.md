# Changelog

All notable changes to invoicer. Format: one `## [version] - date` section per release, newest
first, with `### Added` / `### Changed` / `### Fixed` subsections of `- ` bullets. Unreleased
changes go under `## [Unreleased]`; mention the issue number (`#NN`) when there is one.

## [Unreleased]

## [0.4.0] - 2024-02-12
### Added
- CSV output (`--format csv`).
- `-o/--output` option.
### Fixed
- Quantities like `1.50` were printed as `1.50` instead of `1.5` (#9).

## [0.3.0] - 2024-01-08
### Added
- Line discounts (`-10%`) and tax-exempt lines (`[exempt]`).
### Changed
- Money is rounded half-up instead of half-even (#4).

## [0.2.0] - 2023-12-01
### Added
- Markdown output (`--format md`).
