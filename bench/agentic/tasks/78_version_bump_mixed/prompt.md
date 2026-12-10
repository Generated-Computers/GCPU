Please cut the meshtool 1.9.0 release, dated 2026-12-01.

meshtool's own version (currently 1.8.2) has to become 1.9.0 everywhere it is recorded: `setup.cfg`,
`meshtool/__init__.py`, `include/meshtool_version.h` (the version string and the MAJOR/MINOR/PATCH numbers),
`web/package.json`, the image version label in the `Dockerfile`, and the pinned install command in
`docs/install.md`. Careful: our dependency libmeshio also happens to be at 1.8.2 and is referenced in some of these
files; those references are about libmeshio and must stay as they are.

In `CHANGELOG.rst`, move the entries that are currently under "Unreleased" into a new section for this release,
headed `1.9.0 (2026-12-01)` and underlined with dashes like the existing sections. Put it directly below the
Unreleased section, and keep an empty "Unreleased" section at the top for the next cycle. Don't touch the older
sections.
