Please add a CSV import to our `contacts` tool: `python3 -m contacts [--file PATH] import CSVFILE`.

- The first row of the CSV is a header. The columns `name` and `email` are required and `phone` is optional; header names are matched case-insensitively and ignoring surrounding whitespace, the columns can be in any order, and other columns are ignored. If a required column is missing, print `error: missing column 'name'` (or `'email'`; check `name` first) and exit 1.
- Every value is stripped of surrounding whitespace; a row that is shorter than the header counts its missing values as empty. Rows whose values are all empty (including blank lines) are skipped silently.
- Each remaining row is checked in this order: an empty name is `error: line N: missing name`, an email that `valid_email()` rejects is `error: line N: invalid email 'VALUE'` (the stripped value), where N is the row's line number in the file (the header is line 1). Errors go to stderr, the exit code is 1 and nothing at all is imported (the store file stays unchanged); only the first error is reported.
- A row whose email already exists in the store, or appeared in an earlier row of the same file (case-insensitive, like `add`), is skipped and `skipped duplicate: EMAIL` (the email as written in that row, stripped) is printed to stdout.
- The other rows are added in file order after the existing contacts, stored like `add` stores them (`phone` is `""` when there is no phone column or the value is empty). At the end print `imported N contacts` (always this wording, also for 0 or 1) and exit 0.

Also document the new command in the README.
