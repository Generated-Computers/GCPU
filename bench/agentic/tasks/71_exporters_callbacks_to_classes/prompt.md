The exporter registry in `tabular/exporters.py` is a dict of callback triples (`begin`/`row`/`end`) sharing a `state` dict, and it's getting hard to work with. Please convert it to a class hierarchy:

- Add an abstract base class `tabular.exporters.Exporter` (using `abc`). `__init__(self, out, columns)` stores the output text stream as `self.out` and the column names as a list in `self.columns`. `begin(self)` and `end(self)` are hooks that do nothing by default. `write_row(self, values)` is abstract, so instantiating `Exporter` or a subclass without `write_row` raises `TypeError`. There's a class attribute `name = None`.
- A subclass that sets `name` in its own class body is registered under that name automatically when the class is defined (use `__init_subclass__`). Defining a second class with an already-registered name raises `ValueError` and keeps the first registration. A subclass that doesn't set its own `name` (an intermediate base class, or a tweaked subclass of `CsvExporter`, say) is not registered.
- `get_exporter(name)` returns the registered class and raises `ValueError("unknown format: <name>")` for unknown names. `available_formats()` still returns the sorted list of names.
- The built-in formats become `CsvExporter` (`"csv"`), `JsonExporter` (`"json"`) and `MarkdownExporter` (`"md"`). Per-export state lives on the instance.
- `tabular.run.export(rows, columns, fmt, out)` keeps its signature and return value. For each export it creates one instance and calls `begin()` once, `write_row(values)` for every row, and `end()` once.
- Remove `EXPORTERS` and `register_exporter` completely. Convert `plugins/html_exporter.py` to a subclass named `HtmlExporter` and update the tests and the plugin section of the README. Afterwards nothing in the repo should mention `register_exporter` or `EXPORTERS`.

The output of every format, including the HTML plugin through `--plugin`, must stay byte-for-byte identical.
