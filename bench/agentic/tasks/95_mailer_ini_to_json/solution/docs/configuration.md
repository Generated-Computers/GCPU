# Configuration

mailer reads its settings from `config.json` in the project root: a JSON object with one object per section.
Set the environment variable `MAILER_SETTINGS` to use another file (the test suite uses
`tests/fixtures/test_settings.json`). A missing file,
or a missing section, is an error (`mailer.config.ConfigError`); keys marked optional below can be left out.
Run `python3 -m mailer` to print the effective settings.

Integers and numbers are JSON numbers, booleans are `true`/`false` and lists are JSON arrays. Relative paths are
relative to the project root.

## Example

```json
{
  "smtp": {
    "host": "smtp.example.com",
    "port": 587,
    "use_tls": true,
    "username": "mailer-bot",
    "password_env": "MAILER_SMTP_PASSWORD",
    "timeout": 12.5
  },
  "queue": {
    "directory": "var/queue",
    "max_retries": 5,
    "retry_delays": [30, 120, 600, 1800],
    "dead_letter": false
  },
  "templates": {
    "directory": "templates",
    "default_locale": "en",
    "locales": ["en", "de", "fr"],
    "strict": false
  },
  "ratelimit": {
    "per_minute": 120,
    "burst": 20,
    "exempt_domains": ["example.com", "ops.example.org"]
  },
  "logging": {
    "level": "info",
    "file": "var/log/mailer.log",
    "format": "%(asctime)s %(levelname)s %(name)s: %(message)s",
    "json": false
  }
}
```

## Keys

| section | key | type | default | meaning |
|---|---|---|---|---|
| smtp | host | string | `localhost` | SMTP server |
| smtp | port | integer | `25` | SMTP port |
| smtp | use_tls | boolean | `false` | STARTTLS |
| smtp | username | string | none | login name |
| smtp | password_env | string | `MAILER_SMTP_PASSWORD` | environment variable that holds the password |
| smtp | timeout | number | `30` | connection timeout in seconds |
| queue | directory | path | `var/queue` | queue folder |
| queue | max_retries | integer | `3` | retries before giving up |
| queue | retry_delays | list of integers | `[60]` | seconds before retry 1, 2, ...; the last one repeats |
| queue | dead_letter | boolean | `true` | keep given-up messages in `<directory>/dead` instead of dropping them |
| templates | directory | path | `templates` | template folder (`<directory>/<locale>/<name>.txt`) |
| templates | default_locale | string | `en` | locale used for unknown locales |
| templates | locales | list of strings | `["en"]` | supported locales |
| templates | strict | boolean | `false` | unknown locale is an error instead of falling back |
| ratelimit | per_minute | integer | `60` | messages per recipient per minute |
| ratelimit | burst | integer | `10` | extra messages allowed on top of `per_minute` |
| ratelimit | exempt_domains | list of strings | empty | recipient domains that are never limited |
| logging | level | string | `INFO` | log level (case-insensitive) |
| logging | file | path | none | log file; without it, logs go to stderr |
| logging | format | string | `%(levelname)s %(message)s` | `logging` format string |
| logging | json | boolean | `false` | log one JSON object per line instead |
