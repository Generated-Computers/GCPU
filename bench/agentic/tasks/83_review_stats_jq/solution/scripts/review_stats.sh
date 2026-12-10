#!/bin/bash
# review_stats.sh < export.json > stats.json
# Per-reviewer review counts from a PR export (see README): logins case-insensitive (output lowercase),
# self-reviews and bot reviews ignored, sorted by reviews desc then reviewer asc.
set -euo pipefail
jq '
  [ .[] | .name as $repo
    | (.pulls // [])[]
    | .number as $num | (.author | ascii_downcase) as $author
    | (.reviews // [])[]
    | (.user | ascii_downcase) as $u
    | select($u != $author and ($u | endswith("[bot]") | not))
    | {u: $u, state, repo: $repo, pr: [$repo, $num]} ]
  | group_by(.u)
  | map({reviewer: .[0].u,
         reviews: length,
         approvals: (map(select(.state == "APPROVED")) | length),
         changes_requested: (map(select(.state == "CHANGES_REQUESTED")) | length),
         prs: (map(.pr) | unique | length),
         repos: (map(.repo) | unique)})
  | sort_by(-.reviews, .reviewer)
'
