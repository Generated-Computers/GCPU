#!/bin/bash
# Per-category summary of every data/*.csv: count and total amount, sorted by total (desc), then name.
# usage: bash scripts/summarize.sh   (run from the repo root)
set -euo pipefail
export LC_ALL=C
shopt -s nullglob
files=(data/*.csv)
echo "category,count,total"
[ ${#files[@]} -gt 0 ] || { echo "TOTAL,0,0.00"; exit 0; }
# FNR == 1 skips each file's header; NF < 4 skips blank lines
awk -F, 'FNR > 1 && NF >= 4 { sub(/\r$/, ""); n[$2]++; t[$2] += $4 }
         END { for (c in n) printf "%s,%d,%.2f\n", c, n[c], t[c] }' "${files[@]}" | sort -t, -k3,3nr -k1,1
awk -F, 'FNR > 1 && NF >= 4 { sub(/\r$/, ""); N++; T += $4 }
         END { printf "TOTAL,%d,%.2f\n", N, T }' "${files[@]}"
