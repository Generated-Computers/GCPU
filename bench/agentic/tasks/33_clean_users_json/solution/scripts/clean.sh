#!/bin/bash
# Clean a raw user export: bash scripts/clean.sh < data/raw.json > data/clean.json
# 1. latest updated_at wins per id  2. drop inactive  3. rename/normalize fields  4. sort by id
set -euo pipefail
jq '
  group_by(.id)
  | map(max_by(.updated_at))
  | map(select(.active != false))
  | map({
      id,
      name: .user_name,
      email: (.mail | sub("^\\s+"; "") | sub("\\s+$"; "") | ascii_downcase),
      tags: ((.tags // []) | unique),
      updated_at
    })
  | sort_by(.id)
'
