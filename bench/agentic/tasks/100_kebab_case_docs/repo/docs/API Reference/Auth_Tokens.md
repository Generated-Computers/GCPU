# Auth tokens

## Creating a token

Use the dashboard or `acme token create` (see the [CLI guide](../How-To%20Guides/Using%20the%20CLI.md#tokens)).

## Token format

Tokens look like `acme_live_<32 hex chars>`; treat them as opaque.

## Scopes

`read`, `write` and `admin`. Limits differ per plan, see [Rate Limits](Rate%20Limits.MD#limits-per-plan).
