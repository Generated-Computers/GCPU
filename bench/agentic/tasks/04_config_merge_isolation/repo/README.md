# layered

Layered application configuration: built-in defaults <- profile JSON file(s) <- environment variables.

```python
from layered import load_config
cfg = load_config("staging", "configs", environ=os.environ)
cfg["db"]["host"]
```

- `layered.DEFAULTS` holds the built-in defaults (see `layered/defaults.py`).
- `configs/<profile>.json` overrides them. A profile may contain `"extends": "<other profile>"`; the parent is
  loaded first and the child is merged on top of it.
- `deep_merge(base, override)` returns a new dict: nested dicts are merged recursively, any other value from
  `override` (scalars and lists) replaces the base value. Neither input is modified.
- `apply_env(config, environ, prefix="APP_")` overrides existing keys from environment variables:
  `APP_DB__HOST=x` sets `config["db"]["host"]` (`__` separates levels, names are lower-cased). The text is
  converted to the type of the current value: int, float, bool (`true/false`, `yes/no`, `on/off`, `1/0`,
  case-insensitive), list (comma separated). Unknown keys are ignored.

Run the tests with `python3 -m unittest discover -s tests`
