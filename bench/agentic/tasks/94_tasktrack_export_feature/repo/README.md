# tasktrack

A tiny command-line task tracker. Tasks live in a JSON file (`--store FILE`, else `$TASKTRACK_STORE`, else
`./tasktrack.json`).

```
python3 -m tasktrack add "Write release notes" --due 2024-03-01 --tag docs
python3 -m tasktrack list --status all
python3 -m tasktrack done 3
python3 -m tasktrack stats
```

All commands and their options are documented in [docs/commands.md](docs/commands.md).
`examples/tasks.json` is a small task file to play with:
`python3 -m tasktrack --store examples/tasks.json list --status all`.

Development: Python 3.8+, standard library only. Run the tests with
`python3 -m unittest discover -s tests -q`. See CONTRIBUTING.md before adding a command.
