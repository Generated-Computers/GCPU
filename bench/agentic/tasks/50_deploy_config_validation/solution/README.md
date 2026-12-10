# deployer

Turns a deployment config (JSON) into a rollout plan.

```
python3 -m deployer plan examples/web.json
```

The config format is described by `deployer/schema.py`. Optional keys get defaults (`replicas` 1, `strategy`
`rolling`, `debug` false, healthcheck `/health` every 10 s) before the plan is made.

```
python3 -m deployer check examples/broken.json
```

`check` validates a config against the schema and prints one `<path>: <problem>` line per error (sorted by
path) followed by `found N errors`, or `FILE: OK`. `plan` refuses invalid configs the same way.
