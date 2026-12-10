# buildorder

Compute the order in which to build the modules of a monorepo from a dependency manifest.

Manifest format (`examples/*.txt`): one module per line, `name: dep1, dep2`; a bare `name` or `name:` has no
dependencies. Blank lines and `#` comments are ignored. A module listed more than once accumulates
dependencies. Dependencies that never appear on the left are leaf modules.

```
$ python3 -m buildorder examples/simple.txt
core
utils
api
app
```

```python
from buildorder import DepGraph, CycleError, parse_manifest
graph = parse_manifest(open("examples/simple.txt").read())
graph.build_order()              # every module once, each after all of its dependencies
graph.build_order(["api"])       # only "api" and what it (transitively) needs
```

`build_order()` is deterministic: a depth-first walk that starts from the top-level modules (those nothing
depends on) and visits dependencies in sorted order.
A dependency cycle raises `CycleError` (`.path` and a message like `dependency cycle: a -> b -> a`); the CLI
prints `error: <message>` to stderr and exits with status 1. Unknown `--target` modules exit with status 2.

Run the tests with `python3 -m unittest discover -s tests`
