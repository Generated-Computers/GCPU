#!/bin/bash
# CI step (runs on the Linux build agent): every path setting in build.ini must exist.
# Path settings are all keys in [paths] plus [tests] runner; they are relative to the repo root.
cd "$(dirname "$0")/.." || exit 1
status=0
section=
while IFS= read -r line || [ -n "$line" ]; do
  line=${line%$'\r'}
  case $line in
    \[*\]) section=${line#[}; section=${section%]}; continue ;;
    ''|\;*|\#*) continue ;;
  esac
  key=$(printf '%s' "${line%%=*}" | tr -d ' \t')
  val=$(printf '%s' "${line#*=}" | sed 's/^[ \t]*//; s/[ \t]*$//')
  if [ "$section" = paths ] || [ "$section.$key" = tests.runner ]; then
    if [ -e "$val" ]; then
      echo "ok:      [$section] $key = $val"
    else
      echo "MISSING: [$section] $key = $val"
      status=1
    fi
  fi
done < build.ini
exit $status
