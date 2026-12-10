# envmap

Pass a JSON config to a container through environment variables, and read it back.

```
$ python3 -m envmap flatten examples/config.json --prefix APP > app.env
$ python3 -m envmap unflatten app.env --prefix APP      # prints the config as JSON again
$ python3 -m envmap check examples/config.json          # "ok" if the config survives the round trip
```

```python
from envmap import flatten, unflatten
env = flatten({"db": {"host": "db1", "port": 5432}}, prefix="APP")
# {'APP__db__host': 'db1', 'APP__db__port': '5432'}
unflatten(env, prefix="APP")
# {'db': {'host': 'db1', 'port': 5432}}
```

## Encoding

`flatten(config, prefix="APP")` turns a config (a dict) into a dict of environment variables:

* Every leaf becomes one variable. Its name is the prefix followed by the path to the leaf, joined with
  `__`: `{"db": {"host": "x"}}` -> `APP__db__host`. Names keep the case of the keys.
* Dict keys must match `[A-Za-z][A-Za-z0-9]*(_[A-Za-z0-9]+)*` (letters and digits, single underscores
  between them); any other key raises `ValueError`. The prefix follows the same rule.
* List items use their index as the path segment: `{"hosts": ["a", "b"]}` -> `APP__hosts__0=a`,
  `APP__hosts__1=b`. Items can be scalars, dicts or lists.
* Leaf values: `int`, `float`, `bool` and `None` are written as JSON (`8080`, `0.5`, `true`, `null`).
  A string is written verbatim, unless `json.loads` would accept it (e.g. the strings `8080`, `true`,
  `null`, `[1]` or `"x"`); then it is written JSON-encoded (the string `8080` becomes `"8080"`, with the
  quotes) so that it reads back as a string.
* An empty dict or empty list (anywhere below the top level) is a leaf written as `{}` / `[]`.

`unflatten(env, prefix="APP")` is the inverse:

* It only uses variables whose name starts with `PREFIX__`; for prefix `APP`, names such as `APPLE__x`,
  `APP_V2__x` or `APP` itself are ignored.
* Each value is decoded with `json.loads`; when that fails the value is the verbatim string.
* A container whose path segments are all decimal numbers becomes a list ordered by index. The indices
  must be exactly `0 .. n-1`, otherwise `ValueError` is raised.

For every config made of dicts (with valid keys), lists, strings, ints, floats, bools and `None`,
`unflatten(flatten(cfg, p), p) == cfg`.

## .env files

`dumps(env)` writes one `NAME=value` line per variable, sorted by name; `loads(text)` reads such a file
(blank lines and lines starting with `#` are skipped, the value is everything after the first `=`).
Values containing a newline cannot be written to a .env file (`ValueError`).
