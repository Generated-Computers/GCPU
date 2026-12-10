# svcconf

Layered JSON configuration for our services. A service calls

```python
from svcconf import load_config, ConfigError

cfg = load_config("/etc/orders/prod-eu.json")
port = cfg["db"]["port"]
```

and gets a plain `dict`. To see the effective configuration of a file from the shell:

```
python -m svcconf configs/prod-eu.json
python -m svcconf configs/prod-eu.json --get db.host
```

The example files in `configs/` show the typical layout: `base.json` has the defaults, `prod.json` extends it,
`eu-overrides.json` is a fragment and `prod-eu.json` combines both. `configs/local/dev.json` is a developer setup.

## How configs are loaded

`load_config(path, env=None)` reads the JSON file at `path` and returns a dict. The rules:

1. **extends** - a file may contain `"extends": "other.json"` or a list `"extends": ["a.json", "b.json"]`. The paths
   are relative to the directory of the file that contains the `extends` key (never to the current working
   directory). Every extended file is loaded with these same rules, so it may extend other files itself.
2. **Order** - a list is applied left to right: `b.json` overrides `a.json`, and the file's own keys override
   everything it extends. The `extends` key itself never appears in the result.
3. **Deep merge** - when both sides have an object for the same key, the two objects are merged recursively with
   these same rules. Any other value in the overriding file (string, number, boolean, list) replaces the old one;
   lists are not concatenated.
4. **null deletes** - a `null` value removes that key from the result. `null` values never appear in the returned
   config, at any depth.
5. **Environment overrides** - after all files are merged, every variable in `env` (default: `os.environ`) whose
   name starts with `SVC__` (matched case-insensitively) overrides one value. The rest of the name is split on `__`
   and lower-cased to get the key path: `SVC__DB__PORT=5433` sets `cfg["db"]["port"]`. Variables are applied in
   sorted order of their names. The string value is converted to the type of the value it replaces:
   - boolean: `true`/`false`, `yes`/`no`, `1`/`0` (case-insensitive); anything else is an error
   - integer: a decimal integer such as `5433`; anything else is an error
   - float: anything Python's `float()` accepts
   - string: used as is
   - a key that does not exist yet is added as a string; missing intermediate objects are created
   - overriding an object or a list, or a path that goes through a value that is not an object, is an error
6. **Errors** - a missing file, invalid JSON, a top-level value that is not an object, an `extends` cycle and a bad
   environment value all raise `svcconf.ConfigError`. For a cycle the message is `extends cycle: ` followed by the
   file names (without directories) from the file passed to `load_config` down to the repeated file, joined with
   ` -> `, for example `extends cycle: app.json -> base.json -> app.json`. Extending the same file through two
   different branches (a "diamond") is not a cycle.
7. **Fresh results** - every call returns a new dict. Loading one config, or modifying a returned dict, never
   changes what a later call returns.

## Tests

```
python3 -m unittest discover -s tests
```
