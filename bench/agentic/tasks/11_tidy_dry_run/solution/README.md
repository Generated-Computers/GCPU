# tidy

Remove build and editor junk (`*.pyc`, `__pycache__/`, `build/`, backup files, ...) below a directory.

```
python3 -m tidy [ROOT] [-p PATTERN ...] [-d DIRNAME ...] [-q] [-n]
```

* `ROOT` defaults to the current directory.
* `-p/--pattern` file globs to remove (repeatable; replaces the default patterns).
* `-d/--dir` directory names to remove recursively (repeatable; replaces the default names).
* `-q/--quiet` only print the summary line.
* `-n/--dry-run` only show what would be removed (`would remove <path>` lines and
  `N item(s) would be removed`); nothing is deleted.

Every removed path is printed relative to `ROOT` (`removed build`, `removed pkg/mod.pyc`), followed by a summary line
`N item(s) removed`.

Library use: `tidy.find_junk(root, patterns, dirs)` returns the sorted relative paths, `tidy.remove_paths(root, paths)`
deletes them.

Run the tests with `python3 -m unittest discover -s tests`.
