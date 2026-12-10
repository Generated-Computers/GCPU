# Using the CLI

## init

`acme sync init FOLDER` registers a folder (needs a token, see [tokens](#tokens)).

## status

`acme sync status [--json]` shows pending changes.

## tokens

`acme token create --scope read` (scopes are explained in [Auth tokens](../API%20Reference/Auth_Tokens.md#scopes)).

## restore

`acme backup restore ID`.

## exit codes

| code | meaning |
|------|---------|
| 0 | ok |
| 2 | usage error ([error codes](../API%20Reference/errors.md#cli-exit-codes)) |

Cross-links in your own guides look like this:

~~~md
Read [Deploy to Production](Deploy%20to%20Production.md) before your first rollout.
~~~
