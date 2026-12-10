# deployer

Turns a deployment config (JSON) into a rollout plan.

```
python3 -m deployer plan examples/web.json
```

The config format is described by `deployer/schema.py`. Optional keys get defaults (`replicas` 1, `strategy`
`rolling`, `debug` false, healthcheck `/health` every 10 s) before the plan is made.
