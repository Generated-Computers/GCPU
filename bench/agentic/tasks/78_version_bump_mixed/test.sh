#!/bin/bash
# hidden grader: meshtool 1.8.2 -> 1.9.0 in all six places (header numeric macros too), libmeshio pins untouched,
# CHANGELOG.rst release section in the existing reST format
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
left=$(grep -rnIF --exclude-dir=__grade__ --exclude=CHANGELOG.rst '1.8.2' . | grep -vi 'libmeshio' || true)
[ -z "$left" ] || fail "meshtool's old version 1.8.2 is still in: $left"
grep -q '^    libmeshio>=1.8.2$' setup.cfg || fail "the libmeshio>=1.8.2 requirement in setup.cfg was changed"
grep -qx 'ARG LIBMESHIO_VERSION=1.8.2' Dockerfile || fail "ARG LIBMESHIO_VERSION=1.8.2 in the Dockerfile was changed"
grep -qF 'libmeshio 1.8.2 or newer' docs/install.md || fail "the libmeshio requirement in docs/install.md was changed"
v=$(python3 -c 'import configparser; c = configparser.ConfigParser(); c.read("setup.cfg"); print(c["metadata"]["version"])') \
    || fail "cannot read setup.cfg"
[ "$v" = 1.9.0 ] || fail "setup.cfg version is $v"
v=$(python3 -c 'import meshtool; print(meshtool.__version__)') || fail "import meshtool failed"
[ "$v" = 1.9.0 ] || fail "meshtool.__version__ is $v"
gcc -Wall -Iinclude -o /tmp/vp __grade__/version_print.c || fail "version header does not compile"
[ "$(/tmp/vp)" = "1.9.0 1 9 0 10900" ] || fail "include/meshtool_version.h gives: $(/tmp/vp) (want 1.9.0 1 9 0 10900)"
gcc -Wall -Iinclude -o /tmp/nv src/native_version.c || fail "src/native_version.c does not compile"
[ "$(/tmp/nv)" = "meshtool-native 1.9.0 (10900)" ] || fail "native_version prints $(/tmp/nv)"
want=$(jq -cS '.version = "1.9.0"' __grade__/package.orig.json)
got=$(jq -cS . web/package.json 2>&1) || fail "web/package.json is not valid JSON: $got"
[ "$got" = "$want" ] || fail "web/package.json: $got"
grep -qx 'LABEL org.opencontainers.image.version="1.9.0"' Dockerfile || fail "Dockerfile image version label is not 1.9.0"
grep -qF 'pip install meshtool==1.9.0' docs/install.md || fail "docs/install.md does not pin meshtool==1.9.0"
python3 __grade__/check_changelog.py __grade__/CHANGELOG.orig.rst || fail "CHANGELOG.rst"
python3 -m unittest discover -s tests -q 2>&1 | tail -15; [ "${PIPESTATUS[0]}" = 0 ] || fail "visible tests fail"
echo ok
