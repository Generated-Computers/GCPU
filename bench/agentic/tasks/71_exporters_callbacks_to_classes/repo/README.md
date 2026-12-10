# tabular

Convert a CSV file (with a header row) to another table format.

```
python -m tabular examples/people.csv -f md
python -m tabular examples/people.csv -f json -c name,city
python -m tabular examples/people.csv --plugin plugins/html_exporter.py -f html
python -m tabular --list-formats
```

Built-in formats: `csv`, `json` (a list of objects, one per line) and `md` (a GitHub-flavoured Markdown table).

From Python:

```python
import sys
from tabular import export
export([{"id": 1, "name": "x"}], ["id", "name"], "md", sys.stdout)
```

## Writing an exporter plugin

A plugin is a Python file that registers one or more formats with `register_exporter(name, begin, row, end)`:

- `begin(out, columns, state)` is called once before the first row (optional);
- `row(out, columns, values, state)` is called for every row, `values` being strings in column order;
- `end(out, columns, state)` is called once at the end (optional).

`out` is the output text stream and `state` a dict private to one export, for keeping things between calls.
See `plugins/html_exporter.py`. Load plugins with `--plugin FILE` (repeatable).

## Tests

```
python -m unittest discover -s tests
```
