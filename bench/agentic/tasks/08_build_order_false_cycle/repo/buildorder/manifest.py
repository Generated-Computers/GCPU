"""Parse dependency manifests into a DepGraph."""
import io
import re

from .graph import DepGraph

_NAME = re.compile(r"^[A-Za-z0-9_.\-/]+$")


class ManifestError(ValueError):
    pass


def parse_manifest(text):
    graph = DepGraph()
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, _, rest = line.partition(":")
        name = name.strip()
        if not _NAME.match(name):
            raise ManifestError("line %d: bad module name %r" % (lineno, name))
        graph.add_module(name)
        for dep in rest.split(","):
            dep = dep.strip()
            if not dep:
                continue
            if not _NAME.match(dep):
                raise ManifestError("line %d: bad dependency name %r" % (lineno, dep))
            graph.add_dependency(name, dep)
    return graph


def load_manifest(path):
    with io.open(path, encoding="utf-8") as fh:
        return parse_manifest(fh.read())
