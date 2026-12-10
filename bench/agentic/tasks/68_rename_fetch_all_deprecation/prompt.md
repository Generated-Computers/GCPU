We're renaming `Client.fetch_all()` to `Client.list_items()`, and its `page_size` parameter to `batch_size` (same position, same default of 50). Please do the rename everywhere: in the package (other functions that take a `page_size` and pass it on, like `sync_resource` and `export_csv`, take `batch_size` now), in the CLI (the `--page-size` option becomes `--batch-size`), and in the examples, tests, `docs/usage.md` and `README.md`.

Existing user code has to keep working for a release, so:

- `Client.fetch_all()` stays, with its old signature, and returns the same as `list_items()`, but emits a `DeprecationWarning` with exactly this message: `Client.fetch_all() is deprecated; use Client.list_items() instead`
- `list_items(..., page_size=N)` (as a keyword) is still accepted and works like `batch_size=N`, but emits a `DeprecationWarning` with exactly this message: `the 'page_size' argument is deprecated; use 'batch_size' instead`. Passing both `batch_size` and `page_size` raises `TypeError`.
- Every deprecated call emits exactly one warning (also `fetch_all(..., page_size=N)`), and the warning must be reported at the caller's line, not somewhere inside pagerkit.
- The old `--page-size` CLI option doesn't need to be kept.

Nothing in the package, the CLI or the examples may use the deprecated names any more. When you're done, `fetch_all`, `page_size` and `page-size` should not appear in any file except `pagerkit/client.py` and, if you want to test the shims, a new `tests/test_deprecated.py`.
