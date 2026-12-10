# pagerelay

Relays pager notifications from monitoring systems to on-call phones.

## Configuration

* `config/app.ini` - service settings (`[server]`, `[database]`, `[features]`, ...),
  loaded by `pagerelay.config.load_config()`, which converts numeric and boolean
  values to Python types.
* `config/logging.json` - a `logging.config.dictConfig` dictionary.
* `deploy/compose.yml` - the docker-compose deployment (app + PostgreSQL).

The container reads both config files from `/etc/pagerelay` (see the
`RELAY_CONFIG` and `RELAY_LOG_CONFIG` environment variables in the compose file).

Run the tests with `python3 -m unittest discover -s tests`
