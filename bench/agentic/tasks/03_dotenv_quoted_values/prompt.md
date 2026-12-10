Loading this `.env` file with `envfile.load(".env")` fails:

```
DB_URL=postgres://app:secret@db/app?sslmode=require
GREETING="hello # not a comment"   # shown on the home page
```

It raises `envfile.errors.EnvSyntaxError: line 2: unterminated quoted value`, and when I delete line 2, `DB_URL` comes back as `postgres://app:secret@db/app?sslmode`. Expected `{"DB_URL": "postgres://app:secret@db/app?sslmode=require", "GREETING": "hello # not a comment"}`. Please fix the parser so files like this load correctly; everything else in the format described in the README must keep working.
