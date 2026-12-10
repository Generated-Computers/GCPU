"""Dependency graph with a deterministic topological build order."""


class CycleError(Exception):
    def __init__(self, path):
        self.path = list(path)
        Exception.__init__(self, "dependency cycle: " + " -> ".join(self.path))


class DepGraph(object):
    def __init__(self):
        self._deps = {}

    def __contains__(self, name):
        return name in self._deps

    def __len__(self):
        return len(self._deps)

    def add_module(self, name):
        self._deps.setdefault(name, set())

    def add_dependency(self, module, dependency):
        """`module` depends on `dependency`, i.e. `dependency` must be built first."""
        self.add_module(module)
        self.add_module(dependency)
        self._deps[module].add(dependency)

    def modules(self):
        return sorted(self._deps)

    def dependencies(self, module):
        return sorted(self._deps[module])

    def dependents(self, module):
        return sorted(m for m, deps in self._deps.items() if module in deps)

    def build_order(self, targets=None):
        """Modules in build order: each exactly once, after all of its dependencies.

        With `targets`, only those modules and their transitive dependencies are included.
        Raises KeyError for an unknown target and CycleError for a dependency cycle.
        """
        if targets is None:
            # start from the top-level modules (nothing depends on them), then anything left over
            roots = [m for m in self.modules() if not self._has_dependents(m)]
            roots += [m for m in self.modules() if m not in roots]
        else:
            roots = list(targets)
            for name in roots:
                if name not in self._deps:
                    raise KeyError(name)
        order = []
        done = set()
        for name in roots:
            if name not in done:
                self._visit(name, done, [], order)
        return order

    def _has_dependents(self, module):
        return any(module in deps for deps in self._deps.values())

    def _visit(self, name, done, path, order):
        if name in done:
            return
        if name in path:
            raise CycleError(path[path.index(name):] + [name])
        path.append(name)
        for dep in self.dependencies(name):
            self._visit(dep, done, path, order)
        path.pop()
        done.add(name)
        order.append(name)
