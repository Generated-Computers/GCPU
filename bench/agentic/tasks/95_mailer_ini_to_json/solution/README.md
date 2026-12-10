# mailer

Queues and sends templated e-mails with retries and per-recipient rate limits.

## Setup

1. Edit `config.json` in the project root (see [docs/configuration.md](docs/configuration.md)), or point the
   `MAILER_SETTINGS` environment variable at your own settings file.
2. Put the SMTP password in the environment variable named by `smtp.password_env`.
3. Check the effective settings with `python3 -m mailer`.

## Layout

- `mailer/config.py`: loads the JSON settings file
- `mailer/smtp.py`, `queue.py`, `templates.py`, `ratelimit.py`, `logsetup.py`: one module per settings section
- `templates/<locale>/<name>.txt`: message templates
- `tests/`: unit tests, run with `python3 -m unittest discover -s tests -q`
