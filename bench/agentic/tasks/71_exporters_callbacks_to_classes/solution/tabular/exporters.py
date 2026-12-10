"""Output formats.

An output format is a subclass of Exporter. A subclass that sets the class attribute `name` in its own body is
registered under that name automatically when the class is defined:

    class TsvExporter(Exporter):
        name = "tsv"

        def write_row(self, values):
            self.out.write("\\t".join(values) + "\\n")

For each export, tabular.run.export() creates one instance with the output text stream and the column names,
then calls begin() once, write_row(values) for every row (values are strings in column order) and end() once
(also when there are no rows).
"""
import abc
import csv
import json

_REGISTRY = {}


class Exporter(abc.ABC):
    """Base class of all output formats."""

    #: the format name; subclasses that set it in their own class body are registered automatically
    name = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        name = cls.__dict__.get("name")
        if name is None:
            return
        if name in _REGISTRY:
            raise ValueError("format already registered: %s" % name)
        _REGISTRY[name] = cls

    def __init__(self, out, columns):
        self.out = out
        self.columns = list(columns)

    def begin(self):
        """Called once before the first row. Does nothing by default."""

    @abc.abstractmethod
    def write_row(self, values):
        """Called for every row; `values` are strings in column order."""

    def end(self):
        """Called once after the last row (also when there are no rows). Does nothing by default."""


def get_exporter(name):
    """The Exporter subclass registered as `name`. Raises ValueError for an unknown format."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError("unknown format: %s" % name) from None


def available_formats():
    """Names of all registered formats, sorted."""
    return sorted(_REGISTRY)


class CsvExporter(Exporter):
    """Header line, then one line per row (csv module quoting)."""

    name = "csv"

    def begin(self):
        self.writer = csv.writer(self.out, lineterminator="\n")
        self.writer.writerow(self.columns)

    def write_row(self, values):
        self.writer.writerow(values)


class JsonExporter(Exporter):
    """A list with one object per row, one object per line."""

    name = "json"

    def begin(self):
        self.out.write("[")
        self.count = 0

    def write_row(self, values):
        self.out.write("\n  " if self.count == 0 else ",\n  ")
        self.out.write(json.dumps(dict(zip(self.columns, values)), ensure_ascii=False))
        self.count += 1

    def end(self):
        self.out.write("\n]\n" if self.count else "]\n")


class MarkdownExporter(Exporter):
    """A GitHub-flavoured Markdown table; widths depend on all rows, so rows are buffered."""

    name = "md"

    def begin(self):
        self.rows = []

    def write_row(self, values):
        self.rows.append([v.replace("|", "\\|") for v in values])

    def end(self):
        widths = [max([3, len(c)] + [len(r[i]) for r in self.rows]) for i, c in enumerate(self.columns)]

        def line(cells):
            return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |\n"

        self.out.write(line(self.columns))
        self.out.write("|" + "|".join("-" * (w + 2) for w in widths) + "|\n")
        for r in self.rows:
            self.out.write(line(r))
