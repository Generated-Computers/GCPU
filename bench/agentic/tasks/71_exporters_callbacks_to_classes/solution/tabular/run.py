"""Running an export."""
from tabular.exporters import get_exporter


def _cell(value):
    return "" if value is None else str(value)


def export(rows, columns, fmt, out):
    """Write `rows` (dicts keyed by column name, or sequences in column order) as format `fmt` to the text stream
    `out`. Raises ValueError for an unknown format. Returns the number of rows written."""
    columns = list(columns)
    exporter = get_exporter(fmt)(out, columns)
    exporter.begin()
    n = 0
    for r in rows:
        if isinstance(r, dict):
            values = [_cell(r.get(c)) for c in columns]
        else:
            values = [_cell(v) for v in r]
        exporter.write_row(values)
        n += 1
    exporter.end()
    return n
