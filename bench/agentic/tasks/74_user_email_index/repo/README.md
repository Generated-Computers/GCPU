# members

A tiny membership list stored in SQLite.

```
python3 -m members --db club.db add ada@example.org "Ada Lovelace" --joined 2025-03-01
python3 -m members --db club.db find ADA@example.org
python3 -m members --db club.db list --since 2025-01-01
```

`members/store.py` holds all database access; `init_db()` runs every time a database is opened,
so schema changes there must work on existing databases too.

Tests: `python3 -m unittest discover -s tests`
