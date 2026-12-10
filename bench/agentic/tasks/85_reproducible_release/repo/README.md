# pricetag

Generates price labels. The code that gets shipped lives in `app/`; the version number is in `VERSION`.

## Releasing

Until now releases were packed by hand on whatever machine was at hand, so two builds of the same version never had
the same checksum, and twice an archive shipped with `__pycache__` folders and logs in it. `.releaseignore` lists
what must never be shipped (one glob per line, `#` starts a comment line). The plan is to have a script,
`scripts/release.sh`, that produces `dist/app-<VERSION>.tar.gz` plus a `.sha256` manifest, reproducibly.
