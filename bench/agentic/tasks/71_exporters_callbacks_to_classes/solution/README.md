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

A plugin is a Python file that defines one or more subclasses of `tabular.exporters.Exporter`. A subclass that
sets the class attribute `name` is registered under that name as soon as it is defined:

```python
from tabular.exporters import Exporter

class TsvExporter(Exporter):
    name = "tsv"

    def write_row(self, values):          # required: values are strings in column order
        self.out.write("\t".join(values) + "\n")
```

For each export an instance is created with `self.out` (the output text stream) and `self.columns` (the column
names); `begin()` is called once before the first row and `end()` once at the end (both do nothing by default),
`write_row(values)` for every row. Keep per-export state on `self`. `get_exporter(name)` returns the class
registered under a name. See `plugins/html_exporter.py`. Load plugins with `--plugin FILE` (repeatable).

## Tests

```
python -m unittest discover -s tests
```
