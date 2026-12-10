`python3 -m deployer plan examples/broken.json` dies with a traceback or prints a nonsense plan when a config is wrong. Please add validation against the schema in `deployer/schema.py` (its docstring explains the schema format):

1. A new module `deployer/validate.py` with `validate(config, schema=SCHEMA)` that returns a list of error messages (an empty list for a valid config). It checks the config exactly as read from the file, before any defaults are applied.
2. Each message is `<path>: <problem>`. The path of a top-level key is its name (`replicas`), nested keys are joined with `.` (`image.tag`, `env.WORKERS`, `healthcheck.interval`) and list items use `[index]` (`servers[2].port`). If the config itself is not a JSON object, the result is just `["config: expected object, got <type>"]`.
3. The problems are:
   - `missing required key`: a required field is absent; the path is that of the missing key (`image.tag: missing required key`);
   - `unknown key`: an object has a key its schema doesn't list (`owner: unknown key`);
   - `expected <type>, got <type>`: the expected type is the schema's type name (`string`, `int`, `number`, `bool`, `object`, `map`, `list`), the actual type is one of `null`, `bool`, `int`, `number` (for a float), `string`, `list`, `object`. `int` and `number` never accept a bool, `number` accepts ints and floats, and `map` and `object` both need a JSON object. A value of the wrong type gets no further checks (no choices or range check, and nothing inside it is checked);
   - `must be one of A, B, C`: the value is not in `choices` (listed in schema order, separated by `, `);
   - `must be between MIN and MAX`, `must be >= MIN` or `must be <= MAX`: a number outside its bounds; which form is used depends on whether the schema gives both bounds, only `min` or only `max`, and the bounds are printed with `str()` (e.g. `servers[1].weight: must be between 0 and 1`).
4. The list is sorted by path (plain string comparison, so `servers[10]` comes before `servers[2]`).
5. A new command `python3 -m deployer check FILE`: for a valid config it prints `FILE: OK` and exits with status 0; otherwise it prints every error on its own line followed by `found N errors` (`found 1 error` when there is exactly one) and exits with status 1. FILE is printed exactly as given on the command line.
6. `plan` must validate too: for an invalid config it prints exactly what `check` prints and exits with status 1, without printing a plan. Valid configs are planned as before.
7. For both commands, a missing file prints `error: FILE: file not found` to stderr and a file that isn't valid JSON prints `error: FILE: invalid JSON at line L column C` (L and C from the `json.JSONDecodeError`) to stderr; both exit with status 2 and print nothing to stdout.
