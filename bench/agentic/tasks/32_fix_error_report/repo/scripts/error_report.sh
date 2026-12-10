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

LOG_DIR=${1:-logs}
total=0

for f in $(ls $LOG_DIR/*.log); do
    name=$(basename $f .log)
    errors=$(grep -c ' ERROR ' $f)
    total=$((total + errors))
    printf '%s\t%d\n' "$name" "$errors"
done
printf 'TOTAL\t%d\n' "$total"

echo "top components:"
cat $LOG_DIR/*.log | grep ' ERROR ' | awk '{print $2}' | sort | uniq -c | sort -rn | head -3 \
    | awk '{printf "%s\t%d\n", $2, $1}'
