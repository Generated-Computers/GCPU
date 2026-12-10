"""The package index.

On disk it is a JSON object mapping package name -> version -> list of requirement strings:

    {"web": {"2.1.0": ["http>=2.0", "log"], "2.0.0": ["http>=1.5,<2"]},
     "http": {"2.0.0": [], "1.5.0": []},
     "log": {"1.0": []}}

A requirement may name a package that is not in the index (it simply cannot be installed).
"""
import json

from .errors import IndexFormatError, PkgError, UnknownPackage
from .requirements import parse_requirement
from .version import parse_version, sort_versions


class Index(object):
    def __init__(self, data):
        if not isinstance(data, dict):
            raise IndexFormatError("index must be a JSON object")
        self._pkgs = {}
        for name, versions in data.items():
            if not isinstance(versions, dict):
                raise IndexFormatError("versions of %r must be an object" % name)
            entry = {}
            for version, reqs in versions.items():
                try:
                    parse_version(version)
                    entry[version] = [parse_requirement(r) for r in reqs]
                except (PkgError, TypeError) as e:
                    raise IndexFormatError("%s %s: %s" % (name, version, e))
            self._pkgs[name] = entry

    def __contains__(self, name):
        return name in self._pkgs

    def names(self):
        """All package names, sorted."""
        return sorted(self._pkgs)

    def versions(self, name):
        """Version strings of a package, highest first. Raises UnknownPackage."""
        if name not in self._pkgs:
            raise UnknownPackage(name)
        return sort_versions(self._pkgs[name], reverse=True)

    def requires(self, name, version):
        """Requirements (list of Requirement) of one version of a package."""
        if name not in self._pkgs:
            raise UnknownPackage(name)
        try:
            return list(self._pkgs[name][version])
        except KeyError:
            raise UnknownPackage("%s %s" % (name, version))


def load_index(path):
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except ValueError as e:
            raise IndexFormatError("%s: %s" % (path, e))
    return Index(data)
