# review-metrics

Quarterly code-review metrics for the engineering report.

`data/prs.json` is the pull-request export from our Git server for May 2024: a JSON array
of repositories, each with its pull requests and the reviews submitted on them:

```json
[{"name": "billing-api", "default_branch": "main",
  "pulls": [{"number": 41, "title": "...", "author": "alice", "created_at": "2024-05-02T10:00:00Z",
             "reviews": [{"user": "bob", "state": "APPROVED", "submitted_at": "2024-05-02T12:00:00Z"}]}]}]
```

Review `state` is one of `APPROVED`, `CHANGES_REQUESTED`, `COMMENTED`, `DISMISSED`.
Pull requests without reviews have `"reviews": []`, `"reviews": null`, or no `reviews` key at all
(depends on the server version that exported them). Logins are case-insensitive on the server,
and the export does not normalise them, so `Carol` and `carol` are the same account.
Bot accounts have logins ending in `[bot]`, e.g. `dependabot[bot]`.

Tools available on the reporting box: bash, jq 1.6, coreutils.
