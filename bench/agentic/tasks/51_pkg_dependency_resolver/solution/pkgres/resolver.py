"""Dependency resolution: pick one version of every needed package (see README.md)."""
from .errors import ResolutionError
from .requirements import parse_requirement


def resolve(index, requirements):
    """Resolve requirement strings against an Index; returns {name: version}.

    Depth-first search: the alphabetically first package with constraints but no chosen version is decided
    next, trying its versions from highest to lowest; dead ends are undone (with the constraints they added).
    """
    reqs = [parse_requirement(r) for r in requirements]
    for r in reqs:
        if r.name not in index:
            raise ResolutionError("unknown package %r" % r.name)
    constraints = {}
    for r in reqs:
        constraints.setdefault(r.name, []).append(r.constraint)
    result = _search(index, constraints, {})
    if result is None:
        raise ResolutionError("no solution for: " + ", ".join(r.text for r in reqs))
    return result


def _search(index, constraints, chosen):
    pending = sorted(n for n in constraints if n not in chosen)
    if not pending:
        return dict(chosen)
    name = pending[0]
    versions = index.versions(name) if name in index else []
    for version in versions:
        if not all(c.allows(version) for c in constraints[name]):
            continue
        deps = index.requires(name, version)
        if any(d.name in chosen and not d.constraint.allows(chosen[d.name]) for d in deps):
            continue
        added = {k: list(v) for k, v in constraints.items()}
        for d in deps:
            added.setdefault(d.name, []).append(d.constraint)
        chosen[name] = version
        found = _search(index, added, chosen)
        if found is not None:
            return found
        del chosen[name]
    return None
