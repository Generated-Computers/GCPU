#!/bin/bash
# usage: bash scripts/reconcile.sh HR_CSV APP_TXT
# Prints missing_account,<email> (in HR, no app account) then orphan_account,<email> (app account not in HR).
set -euo pipefail
export LC_ALL=C
[ $# -eq 2 ] || { echo "usage: $0 HR_CSV APP_TXT" >&2; exit 2; }
hr=$(mktemp); app=$(mktemp)
trap 'rm -f "$hr" "$app"' EXIT

# HR: the email is the last field (names may be quoted and contain commas); skip the header and empty emails
tr -d '\r' < "$1" | awk -F, 'NR > 1 { e = $NF; gsub(/^[ \t]+|[ \t]+$/, "", e); if (e != "") print tolower(e) }' | sort -u > "$hr"
tr -d '\r' < "$2" | awk '{ e = $0; gsub(/^[ \t]+|[ \t]+$/, "", e); if (e != "") print tolower(e) }' | sort -u > "$app"

comm -23 "$hr" "$app" | sed 's/^/missing_account,/'
comm -13 "$hr" "$app" | sed 's/^/orphan_account,/'
