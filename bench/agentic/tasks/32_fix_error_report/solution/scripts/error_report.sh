#!/bin/bash
# error_report.sh - summarize ERROR lines across log files
#
# usage: bash scripts/error_report.sh [LOG_DIR]        (LOG_DIR defaults to logs)
#
# Log lines look like:  2024-06-01T10:00:00Z LEVEL component message...
# An "ERROR line" is a line whose LEVEL field is ERROR.
#
# Output (fields separated by a single tab):
#   one line per *.log file in LOG_DIR, sorted by file name:  <file name without .log>  <number of ERROR lines>
#   TOTAL  <sum over all files>
#   top components:
#   up to 3 lines  <component>  <number of ERROR lines>, most errors first, ties by component name (A-Z)
set -euo pipefail
export LC_ALL=C

LOG_DIR=${1:-logs}
total=0

shopt -s nullglob
files=("$LOG_DIR"/*.log)

for f in "${files[@]}"; do
    name=$(basename "$f" .log)
    errors=$(awk '$2 == "ERROR"' "$f" | wc -l)
    errors=$((errors + 0))
    total=$((total + errors))
    printf '%s\t%d\n' "$name" "$errors"
done
printf 'TOTAL\t%d\n' "$total"

echo "top components:"
if [ ${#files[@]} -gt 0 ]; then
    awk '$2 == "ERROR" { print $3 }' "${files[@]}" | sort | uniq -c | sort -k1,1nr -k2,2 \
        | awk 'NR <= 3 { printf "%s\t%d\n", $2, $1 }'
fi
