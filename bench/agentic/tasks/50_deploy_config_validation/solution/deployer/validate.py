"""Validating configs against the schema (see deployer/schema.py)."""
from .schema import SCHEMA


def type_name(value):
    """JSON-ish type name of a value: null, bool, int, number, string, list, object."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _type_ok(expected, value):
    actual = type_name(value)
    if expected == "number":
        return actual in ("int", "number")
    if expected in ("object", "map"):
        return actual == "object"
    return actual == expected


def _join(path, key):
    return "%s.%s" % (path, key) if path else key


def _check(node, value, path, errors):
    t = node["type"]
    if not _type_ok(t, value):
        errors.append((path, "expected %s, got %s" % (t, type_name(value))))
        return
    if "choices" in node and value not in node["choices"]:
        errors.append((path, "must be one of %s" % ", ".join(node["choices"])))
        return
    lo, hi = node.get("min"), node.get("max")
    if t in ("int", "number") and ((lo is not None and value < lo) or (hi is not None and value > hi)):
        if lo is not None and hi is not None:
            msg = "must be between %s and %s" % (lo, hi)
        elif lo is not None:
            msg = "must be >= %s" % lo
        else:
            msg = "must be <= %s" % hi
        errors.append((path, msg))
        return
    if t == "object":
        fields = node["fields"]
        for key, sub in fields.items():
            if key in value:
                _check(sub, value[key], _join(path, key), errors)
            elif sub.get("required"):
                errors.append((_join(path, key), "missing required key"))
        for key in value:
            if key not in fields:
                errors.append((_join(path, key), "unknown key"))
    elif t == "map":
        for key, item in value.items():
            _check(node["values"], item, _join(path, key), errors)
    elif t == "list":
        for i, item in enumerate(value):
            _check(node["items"], item, "%s[%d]" % (path, i), errors)


def validate(config, schema=SCHEMA):
    """List of error messages ('<path>: <problem>'), sorted by path; [] if the config is valid."""
    if not isinstance(config, dict):
        return ["config: expected object, got %s" % type_name(config)]
    errors = []
    _check(schema, config, "", errors)
    errors.sort(key=lambda e: e[0])
    return ["%s: %s" % e for e in errors]
