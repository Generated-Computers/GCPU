# meshtool

Inspect, repair and simplify triangle meshes.

```
pip install meshtool
meshtool info model.obj
```

See `docs/install.md` for installation options and `CHANGELOG.rst` for the release history.

The repository contains the Python package (`meshtool/`), the header of the native extension
(`include/meshtool_version.h`), the web viewer (`web/`) and the container build (`Dockerfile`).

Run the tests with `python3 -m unittest discover -s tests`.
