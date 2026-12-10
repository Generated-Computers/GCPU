#!/bin/bash
# Build a reproducible release of app/:
#   dist/app-<VERSION>.tar.gz   regular files only, entries app-<VERSION>/<path>, byte-sorted, owner 0:0,
#                               mode 0644, mtime 2024-01-01 00:00:00 UTC, gzip without name/timestamp
#   dist/app-<VERSION>.sha256   sha256sum lines for the same files, same order
# Files are skipped when their name or any folder name below app/ matches a glob in .releaseignore.
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")/.."

version=$(tr -d ' \t\r\n' < VERSION)
[ -n "$version" ] || { echo "release.sh: VERSION is empty" >&2; exit 1; }
name="app-$version"

patterns=()
if [ -f .releaseignore ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line%$'\r'}
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [ -z "$line" ] && continue
    case $line in \#*) continue ;; esac
    patterns+=("$line")
  done < .releaseignore
fi

ignored() {    # $1 = path relative to app/
  local comp pat
  local -a parts
  IFS=/ read -r -a parts <<< "$1"
  for comp in "${parts[@]}"; do
    for pat in ${patterns[@]+"${patterns[@]}"}; do
      # shellcheck disable=SC2053
      [[ $comp == $pat ]] && return 0
    done
  done
  return 1
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd app && find . -type f -print0) | while IFS= read -r -d '' f; do
  f=${f#./}
  ignored "$f" || printf '%s\n' "$f"
done | sort > "$tmp/files"

mkdir -p dist
tar --create --format=gnu --no-recursion --verbatim-files-from \
    --owner=0 --group=0 --numeric-owner --mode=0644 --mtime=@1704067200 \
    --transform "s|^|$name/|" -C app -T "$tmp/files" -f - | gzip -n -9 > "$tmp/out.tar.gz"
mv "$tmp/out.tar.gz" "dist/$name.tar.gz"

while IFS= read -r f; do
  h=$(sha256sum < "app/$f")
  printf '%s  %s\n' "${h%% *}" "$name/$f"
done < "$tmp/files" > "dist/$name.sha256"
echo "built dist/$name.tar.gz ($(wc -l < "$tmp/files") files)"
