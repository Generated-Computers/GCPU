# Design notes

Why the sync protocol looks the way it does.

The client batches changes and sends at most one request per second per folder, which keeps
us far below the public [rate limits](docs/api-reference/rate-limits.md#limits-per-plan).
Tokens are opaque on purpose, see [token format](docs/api-reference/auth-tokens.md#token-format).

Conflict handling is described in the [FAQ](docs/faq.md#what-happens-on-a-conflict).
