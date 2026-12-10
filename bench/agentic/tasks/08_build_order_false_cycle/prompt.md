Our deploy script started crashing after we added the `billing` service:

```
Traceback (most recent call last):
  File "deploy.py", line 5, in <module>
    order = graph.build_order()
  File "/workspace/buildorder/graph.py", line 57, in build_order
    self._visit(name, seen, [], order)
  File "/workspace/buildorder/graph.py", line 69, in _visit
    self._visit(dep, seen, path, order)
  File "/workspace/buildorder/graph.py", line 69, in _visit
    self._visit(dep, seen, path, order)
  File "/workspace/buildorder/graph.py", line 69, in _visit
    self._visit(dep, seen, path, order)
  File "/workspace/buildorder/graph.py", line 65, in _visit
    raise CycleError(path + [name])
buildorder.graph.CycleError: dependency cycle: gateway -> auth -> db -> common
```

There is no cycle in `examples/services.txt`, and `python3 -m buildorder examples/services.txt` also prints `error: dependency cycle: gateway -> auth -> db -> common` and exits with status 1. Please fix it: modules that share dependencies must get a valid build order (every module exactly once, after all of its dependencies; also when using `build_order(targets)` / `--target`), while real cycles, including a module that depends on itself, must still raise `CycleError` (CLI exit status 1).
