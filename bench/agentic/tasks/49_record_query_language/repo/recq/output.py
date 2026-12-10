"""Output formats: jsonl (default) and table."""
import json

from .fields import MISSING, get_field


def project(record, fields):
    if not fields:
        return record
    out = {}
    for f in fields:
        v = get_field(record, f)
        out[f] = None if v is MISSING else v
    return out


def format_jsonl(records, fields=None):
    return "".join(json.dumps(project(r, fields), ensure_ascii=False) + "\n" for r in records)


def format_table(records, fields):
    rows = [[("" if v is None else str(v)) for v in project(r, fields).values()] for r in records]
    widths = [max([len(f)] + [len(row[i]) for row in rows]) for i, f in enumerate(fields)]
    lines = ["  ".join(f.ljust(w) for f, w in zip(fields, widths)).rstrip()]
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows]
    return "\n".join(lines) + "\n"
