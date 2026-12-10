# pkgres

A small package index with version constraints, the base of our internal installer.

## Index

`data/index.json` maps package name -> version -> list of requirement strings (see `pkgres/index.py`).

* **Versions** are dot-separated integers compared numerically, missing parts count as 0
  (`1.2 == 1.2.0 < 1.10`).
* **Requirements** are a lowercase package name optionally followed by a constraint: `log`, `http>=1.5,<3`,
  `tls==1.1`. A constraint is a comma-separated list of clauses with the operators `== != >= <= > <`; all
  clauses must hold.

## Command line

```
python3 -m pkgres [--index FILE] versions NAME          # versions of a package, highest first
python3 -m pkgres [--index FILE] deps NAME VERSION      # requirements of one version
```

Errors are printed as `error: MESSAGE` on stderr. Unknown packages exit with 1; a malformed index or
requirement exits with 2.

## Python API

```python
from pkgres import load_index, parse_requirement
idx = load_index("data/index.json")
idx.versions("http")              # ['2.1.0', '2.0.0', '1.6.2', '1.5.0']
idx.requires("web", "3.0.0")      # [Requirement(name='http', ...), ...]
parse_requirement("http>=1.5,<3").constraint.allows("2.0")   # True
```
