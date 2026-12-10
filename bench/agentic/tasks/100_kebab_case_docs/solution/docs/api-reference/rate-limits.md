# Rate limits

## Limits per plan

| plan | requests/min |
|------|--------------|
| free | 60 |
| team | 600 |

Exceeding the limit returns [HTTP 429](errors.md#http-errors). Why the client stays below it:
[design notes](../../Design%20Notes.md).
