"""Loading JSON-lines files."""
import json


def load_jsonl(path):
    """List of records (dicts) from a JSON-lines file; blank lines are skipped."""
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError as e:
                raise ValueError("%s:%d: invalid JSON (%s)" % (path, lineno, e))
            if not isinstance(rec, dict):
                raise ValueError("%s:%d: record must be a JSON object" % (path, lineno))
            records.append(rec)
    return records
