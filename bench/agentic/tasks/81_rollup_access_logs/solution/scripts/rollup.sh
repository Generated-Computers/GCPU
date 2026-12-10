#!/bin/bash
# rollup.sh [LOG_DIR]: per-day requests / 5xx errors / body bytes over access.log and its rotations
# (access.log, access.log.N, access.log.N.gz directly in LOG_DIR), as CSV sorted by date.
set -euo pipefail
dir=${1:-logs}
export LC_ALL=C

emit() {
    local f base n
    for f in "$dir"/access.log "$dir"/access.log.*; do
        [ -f "$f" ] || continue
        base=${f##*/}
        n=${base#access.log}
        if [ "$base" = access.log ]; then
            cat -- "$f"
        elif [[ $n =~ ^\.[0-9]+$ ]]; then
            cat -- "$f"
        elif [[ $n =~ ^\.[0-9]+\.gz$ ]]; then
            gzip -dc -- "$f"
        fi
        echo    # a last line without newline must not merge with the next file
    done
}

echo "date,requests,errors,bytes"
emit | awk -F'"' '
BEGIN {
    split("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec", m, " ")
    for (i = 1; i <= 12; i++) mon[m[i]] = sprintf("%02d", i)
}
NF < 3 { next }
{
    # $1 = addr - user [dd/Mon/yyyy:hh:mm:ss +zone]   $2 = request   $3 = " status bytes "
    p = index($1, "[")
    ts = substr($1, p + 1, 11)                 # dd/Mon/yyyy
    day = substr(ts, 8, 4) "-" mon[substr(ts, 4, 3)] "-" substr(ts, 1, 2)
    split($3, a, " ")
    req[day]++
    if (a[1] + 0 >= 500) err[day]++
    if (a[2] != "-") by[day] += a[2]
}
END {
    for (d in req) printf "%s,%d,%d,%d\n", d, req[d], err[d], by[d]
}' | sort
