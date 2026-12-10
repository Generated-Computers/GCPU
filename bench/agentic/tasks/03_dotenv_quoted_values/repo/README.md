# envfile

Parse `.env` files into a dict (stdlib only).

```python
import envfile
cfg = envfile.load(".env")                 # {"KEY": "value", ...}
envfile.load_into_environ(".env", os.environ)
```

## Format

- One `KEY=VALUE` per line. Keys match `[A-Za-z_][A-Za-z0-9_]*`. Whitespace around the key and the value is
  ignored. The value is everything after the **first** `=` (values may contain `=`). `KEY=` gives `""`.
- An optional `export ` prefix is ignored (`export KEY=VALUE`).
- Blank lines and lines starting with `#` are skipped.
- Unquoted values end at an inline comment: a `#` preceded by whitespace (`PORT=5432  # db port` -> `5432`).
  A `#` not preceded by whitespace is part of the value (`URL=/page#top`).
- `'single quoted'` values are taken literally (no escapes, no interpolation).
- `"double quoted"` values support the escapes `\n`, `\t`, `\"` and `\\`, and `${VAR}` interpolation.
- Inside quotes, `#` is an ordinary character. After the closing quote only whitespace and an optional
  `# comment` may follow.
- `${VAR}` in unquoted and double-quoted values is replaced by an earlier key of the same file, else by the
  `environ` mapping passed to `parse`/`load`, else by the empty string.
- Malformed lines (no `=`, bad key, unterminated quote) raise `envfile.EnvSyntaxError` with the line number.

Run the tests with `python3 -m unittest discover -s tests`
