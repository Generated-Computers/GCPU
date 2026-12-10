`shopdb/migrate.py` works on a fresh database, but real upgrades are broken. I tried it on the production snapshots in `fixtures/` (load one with `python -m shopdb.load fixtures/shop_v1.sql /tmp/v1.db`, then run `python -m shopdb.migrate /tmp/v1.db`):

- Upgrading `shop_v2.sql` (schema version 2) crashes with `sqlite3.OperationalError: duplicate column name: phone`, and running the migration a second time on an up-to-date database crashes too.
- Upgrading `shop_v1.sql` "succeeds", but afterwards the customers' names and emails are mixed up, `idx_customers_phone` is gone, and every order has disappeared.
- When a migration fails halfway through, the database is left half-migrated and already carries the new `user_version`.

Please fix `migrate.py` so it actually provides the guarantees in its docstring and the README:

- Upgrading from any older version keeps all data (customer ids, names, phones, orders) and ends with exactly the schema, indexes included, that a fresh database gets.
- `migrate()` on an up-to-date database applies nothing.
- Each migration is atomic. If one fails, the database is left exactly as it was before that migration: previous `user_version` and no partial changes, DDL like `CREATE TABLE` included. The exception propagates to the caller.
- Foreign key enforcement is on for the connection when `migrate()` returns, including after a failure.

Keep the structure: `MIGRATIONS` stays a list of `(version, function(conn))` pairs that `migrate()` reads when it's called, and `migrate()` still returns the list of versions it applied. The CLI output shouldn't change.
