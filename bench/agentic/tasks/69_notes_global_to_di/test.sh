#!/bin/bash
# hidden grader: global connection replaced by Database/NoteRepository DI, --db/NOTES_DB precedence, CLI unchanged
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
bad=$(grep -rnI --exclude-dir=__grade__ --exclude-dir=__pycache__ -e 'get_conn' -e 'DB_PATH' . || true)
[ -z "$bad" ] || fail "get_conn / DB_PATH still referenced: $bad"
python3 -c "import notes.cli, notes.db, notes.repo, notes.export, notes.config" || fail "package does not import"
python3 -m unittest discover -s tests -q 2>&1 | tail -n 20 | tee /tmp/visible.log
grep -q '^OK' /tmp/visible.log || fail "visible tests fail"
python3 -m unittest discover -s __grade__ -q 2>&1 | tail -n 40 | tee /tmp/hidden.log
grep -q '^OK' /tmp/hidden.log || fail "hidden tests fail"
echo ok
