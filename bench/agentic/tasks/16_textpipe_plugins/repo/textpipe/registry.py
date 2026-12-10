"""Transform registry: name -> (function(text, *args) -> text, min_args, max_args)."""


class TransformError(Exception):
    """A bad transform spec or argument."""


_REGISTRY = {}


def register(name, min_args=0, max_args=0):
    """Decorator registering fn(text, *args) under `name`; it accepts min_args..max_args string arguments."""
    def deco(fn):
        if name in _REGISTRY:
            raise ValueError("duplicate transform: %s" % name)
        _REGISTRY[name] = (fn, min_args, max_args)
        return fn
    return deco


def names():
    return sorted(_REGISTRY)


def parse_spec(spec):
    """'replace:a:b' -> ('replace', ['a', 'b'])"""
    parts = spec.split(":")
    return parts[0], parts[1:]


def build(specs):
    """Resolve specs to a list of (fn, args); raises TransformError for unknown names or bad argument counts."""
    steps = []
    for spec in specs:
        name, args = parse_spec(spec)
        if name not in _REGISTRY:
            raise TransformError("unknown transform: %s" % name)
        fn, lo, hi = _REGISTRY[name]
        if not lo <= len(args) <= hi:
            raise TransformError("%s: expected %d to %d argument(s), got %d" % (name, lo, hi, len(args)))
        steps.append((fn, args))
    return steps


def run(text, specs):
    """Apply the transform specs to text, in order."""
    for fn, args in build(specs):
        text = fn(text, *args)
    return text
