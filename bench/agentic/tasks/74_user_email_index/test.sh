#!/bin/bash
# hidden grader: find_by_email is one query backed by idx_users_email_lower on lower(email), created by init_db
cd /workspace
fail() { echo "FAIL: $*"; exit 1; }
out=$(python3 -m unittest discover -s tests -q 2>&1) || { echo "$out" | tail -30; fail "visible tests fail"; }
out=$(python3 -m unittest discover -s __grade__ -q 2>&1) || { echo "$out" | tail -40; fail "hidden index tests fail"; }
db=/tmp/cli.db; rm -f $db
python3 -m members --db $db add "Ada@Example.org" "Ada Lovelace" --joined 2025-03-01 >/dev/null || fail "members add failed"
[ "$(python3 -m members --db $db find ' ADA@example.ORG')" = "$(printf '1\tAda@Example.org\tAda Lovelace\t2025-03-01')" ] || fail "members find output changed"
python3 -m members --db $db find nobody@example.org >/dev/null 2>&1 && fail "members find of a missing email should exit 1"
echo ok
