`pkgres` can list versions and requirements, but our installer still picks versions by hand. Please add a resolver.

Add `resolve(index, requirements)` in a new module `pkgres/resolver.py` (also exported as `pkgres.resolve`). `index` is an `Index`, `requirements` is a list of requirement strings like `"web>=2.0,<3"` or `"log"` (parse them with `parse_requirement`, so invalid ones raise `RequirementError`). It returns a dict mapping each package to install to the chosen version string, exactly as written in the index.

Our lock files depend on the result being deterministic, so implement exactly this depth-first search:

1. The constraints on a package are those of the top-level requirements plus the requirements of every version chosen so far.
2. Repeatedly decide the alphabetically first package (plain string order) that has at least one constraint but no chosen version yet. Try its versions from highest to lowest, skipping versions that don't satisfy all constraints currently on that package. Choosing a version adds its requirements as constraints; if one of them is not satisfied by a version that was already chosen for that package, the choice fails.
3. When every package with constraints has a chosen version, that is the result.
4. When a choice leads to a dead end, undo it, including the constraints it added, and try the next lower version; when a package has no version left to try, go back and change the previous choice. A package that isn't in the index has no versions.

The result must contain exactly the packages that have a chosen version (nothing left over from abandoned choices). Errors raise `pkgres.errors.ResolutionError` (already defined): if a top-level requirement names a package that isn't in the index, raise `unknown package 'NAME'` before searching; if the search fails, the message is `no solution for: ` followed by the requirement strings joined with `, ` (e.g. `no solution for: web>=3, tmpl<1.3`).

Also add a CLI command `python3 -m pkgres [--index FILE] resolve REQ [REQ ...]` that prints one `name==version` line per package, sorted by name, and exits 0. A `ResolutionError` prints `error: MESSAGE` to stderr and exits 1; malformed requirements keep the existing exit code 2. For example, `python3 -m pkgres resolve cli "log<1.3"` prints `cli==1.0.0` and `log==1.2.0`.
