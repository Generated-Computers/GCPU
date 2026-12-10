#!/bin/bash
# collect.sh SRC_DIR OUT_FILE
#
# Merges all CSV exports found under SRC_DIR into one CSV file, OUT_FILE.
#
#  * Every *.csv file under SRC_DIR is used, at any depth. Directory and file names may contain
#    spaces and other punctuation (but never commas, double quotes or newlines).
#  * All files have the same header line. OUT_FILE starts with that header followed by ",source",
#    then every data row of every file, copied unchanged, followed by "," and the file's path
#    relative to SRC_DIR (e.g. "2024-01/south east.csv").
#  * Files are processed in byte-wise (C locale) order of their relative paths.
#  * 0-byte files are skipped and not counted. A file with just the header line counts as a file
#    with 0 rows.
#  * Empty lines are ignored. A last line without a trailing newline is still a normal row.
#  * Finally prints "collected N files, M rows" to stderr (N = files used, M = data rows written)
#    and exits with status 0.
set -euo pipefail

SRC=${1%/}
OUT=$2
nfiles=0
nrows=0

: > "$OUT"
while IFS= read -r -d '' rel; do
    f=$SRC/$rel
    [ -s "$f" ] || continue
    first=1
    while IFS= read -r line || [ -n "$line" ]; do
        if [ "$first" -eq 1 ]; then
            first=0
            if [ "$nfiles" -eq 0 ]; then
                printf '%s,source\n' "$line" > "$OUT"
            fi
            continue
        fi
        [ -n "$line" ] || continue
        printf '%s,%s\n' "$line" "$rel" >> "$OUT"
        nrows=$((nrows + 1))
    done < "$f"
    nfiles=$((nfiles + 1))
done < <(cd "$SRC" && find . -type f -name '*.csv' -print0 | sed -z 's|^\./||' | LC_ALL=C sort -z)

echo "collected $nfiles files, $nrows rows" >&2
