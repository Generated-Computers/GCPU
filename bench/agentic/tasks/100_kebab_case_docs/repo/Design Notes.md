# Design notes

Why the sync protocol looks the way it does.

The client batches changes and sends at most one request per second per folder, which keeps
us far below the public [rate limits](docs/API%20Reference/Rate%20Limits.MD#limits-per-plan).
Tokens are opaque on purpose, see [token format](<docs/API Reference/Auth_Tokens.md#token-format>).

Conflict handling is described in the [FAQ](docs/FAQ.md#what-happens-on-a-conflict).
