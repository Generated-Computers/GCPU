"""Running an export."""
from tabular.exporters import EXPORTERS


def _cell(value):
    return "" if value is None else str(value)


def export(rows, columns, fmt, out):
    """Write `rows` (dicts keyed by column name, or sequences in column order) as format `fmt` to the text stream
    `out`. Raises ValueError for an unknown format. Returns the number of rows written."""
    try:
        exporter = EXPORTERS[fmt]
    except KeyError:
        raise ValueError("unknown format: %s" % fmt) from None
    columns = list(columns)
    state = {}
    exporter["begin"](out, columns, state)
    n = 0
    for r in rows:
        if isinstance(r, dict):
            values = [_cell(r.get(c)) for c in columns]
        else:
            values = [_cell(v) for v in r]
        exporter["row"](out, columns, values, state)
        n += 1
    exporter["end"](out, columns, state)
    return n
