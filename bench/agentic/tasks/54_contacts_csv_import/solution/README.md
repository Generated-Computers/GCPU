# contacts

A tiny address book kept in a JSON file.

```
python3 -m contacts [--file PATH] add NAME EMAIL [--phone PHONE]
python3 -m contacts [--file PATH] list
python3 -m contacts [--file PATH] find TEXT
```

The store is `contacts.json` in the current directory unless `--file` (or the `CONTACTS_FILE` environment
variable) says otherwise. Each contact has a `name`, an `email` and a `phone` (may be empty).

* Emails must look like `local@domain.tld` (see `contacts/validate.py`).
* Emails are unique, compared case-insensitively; the email is stored as it was entered.
* `list` prints one contact per line, in the order they were added: `name <email> phone`
  (without the trailing space when the phone is empty).
* `find TEXT` lists the contacts whose name or email contains TEXT (case-insensitive).

Errors are printed to stderr as `error: <message>` and the exit code is 1.

## Importing from CSV

```
python3 -m contacts [--file PATH] import CSVFILE
```

The first row is a header with the columns `name`, `email` (required) and `phone` (optional), in any order and
case-insensitive; other columns are ignored. Values are stripped and empty rows skipped. Rows with an empty name or
an invalid email abort the import (`error: line N: ...`, exit 1, nothing imported). Rows whose email already exists
are skipped with `skipped duplicate: EMAIL`. Finally `imported N contacts` is printed.
