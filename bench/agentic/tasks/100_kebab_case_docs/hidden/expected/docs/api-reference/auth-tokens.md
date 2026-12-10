# Auth tokens

## Creating a token

Use the dashboard or `acme token create` (see the [CLI guide](../how-to-guides/using-the-cli.md#tokens)).

## Token format

Tokens look like `acme_live_<32 hex chars>`; treat them as opaque.

## Scopes

`read`, `write` and `admin`. Limits differ per plan, see [Rate Limits](rate-limits.md#limits-per-plan).
