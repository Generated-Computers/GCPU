"""Output formats.

Each format is a set of three callbacks that share a per-export `state` dict:

    begin(out, columns, state)           called once before the first row
    row(out, columns, values, state)     called for every row; values are strings in column order
    end(out, columns, state)             called once after the last row (also when there are no rows)

`out` is a text stream, `columns` the list of column names. New formats are added with
register_exporter(name, begin, row, end); begin and end are optional.
"""
import csv
import json

EXPORTERS = {}


def _noop(out, columns, state):
    pass


def register_exporter(name, begin=None, row=None, end=None):
    """Register an output format. Raises ValueError if the name is taken, TypeError without a row callback."""
    if name in EXPORTERS:
        raise ValueError("format already registered: %s" % name)
    if row is None:
        raise TypeError("an exporter needs a row callback")
    EXPORTERS[name] = {"begin": begin or _noop, "row": row, "end": end or _noop}


def available_formats():
    """Names of all registered formats, sorted."""
    return sorted(EXPORTERS)


# --- csv: header line, then one line per row (csv module quoting) ---

def _csv_begin(out, columns, state):
    state["writer"] = csv.writer(out, lineterminator="\n")
    state["writer"].writerow(columns)


def _csv_row(out, columns, values, state):
    state["writer"].writerow(values)


# --- json: a list with one object per row, one object per line ---

def _json_begin(out, columns, state):
    out.write("[")
    state["count"] = 0


def _json_row(out, columns, values, state):
    out.write("\n  " if state["count"] == 0 else ",\n  ")
    out.write(json.dumps(dict(zip(columns, values)), ensure_ascii=False))
    state["count"] += 1


def _json_end(out, columns, state):
    out.write("\n]\n" if state["count"] else "]\n")


# --- md: a GitHub-flavoured Markdown table; widths depend on all rows, so rows are buffered ---

def _md_begin(out, columns, state):
    state["rows"] = []


def _md_row(out, columns, values, state):
    state["rows"].append([v.replace("|", "\\|") for v in values])


def _md_end(out, columns, state):
    rows = state["rows"]
    widths = [max([3, len(c)] + [len(r[i]) for r in rows]) for i, c in enumerate(columns)]

    def line(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |\n"

    out.write(line(columns))
    out.write("|" + "|".join("-" * (w + 2) for w in widths) + "|\n")
    for r in rows:
        out.write(line(r))


register_exporter("csv", _csv_begin, _csv_row)
register_exporter("json", _json_begin, _json_row, _json_end)
register_exporter("md", _md_begin, _md_row, _md_end)
