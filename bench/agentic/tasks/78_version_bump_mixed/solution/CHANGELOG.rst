Changelog
=========

Unreleased
----------

1.9.0 (2026-12-01)
------------------

- Added ``meshtool simplify --target-faces``.
- ``meshtool info`` now prints the bounding box.
- Fixed a crash when reading OBJ files with empty groups.

1.8.2 (2026-10-14)
------------------

- Fixed normals being flipped by ``meshtool repair`` on meshes with degenerate faces.

1.8.1 (2026-09-02)
------------------

- Fixed ``meshtool --version`` printing the wrong version.
- Documented the container image in ``docs/install.md``.

1.8.0 (2026-07-21)
------------------

- Added the web viewer (``web/``).
- Added ``Mesh.drop_unused_vertices()``.
