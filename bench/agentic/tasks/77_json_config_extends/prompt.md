Our config loader `svcconf` doesn't do what its README promises, and several of these problems have already hit us
in production:

- configs that use `extends` only load when the process runs from inside `configs/`; `extends` paths are supposed
  to be relative to the file that contains them
- `prod.json` overrides `db.host`, and the result loses `db.port`, `db.name` and the rest of the `db` section
- `prod-eu.json` extends `["prod.json", "eu-overrides.json"]` but ends up with prod's region instead of the EU one
- in a long-running worker, loading one config changes what later `load_config` calls return
- `SVC__FEATURES__BETA=false` turns the beta flag on
- a config that (indirectly) extends itself crashes with a RecursionError

Please fix the package so that `load_config` follows every rule in the "How configs are loaded" section of
README.md. That section is the spec, so check each rule, not only the symptoms above; the tests in `tests/` only
cover part of it. Keep the public API (`svcconf.load_config`, `svcconf.ConfigError`) and the
`python -m svcconf` CLI as they are.
