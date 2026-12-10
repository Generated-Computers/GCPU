# Deploy to production

1. Create a token with the `write` scope ([how](../api-reference/auth-tokens.md#scopes)).
2. Take a backup first: [Backup & Restore](backup-restore.md).
3. Roll out with `acme deploy --env prod`.

![Dashboard after deploy](../img/screen-shot-1.png "Dashboard")
