Please add a priority to bugbox issues, end to end. The values are `low`, `normal`, `high` and `urgent`, and the default is `normal`; it is stored in each record under a `priority` key (records written by older versions don't have the key and must be treated as `normal`). What I need:

- `create TITLE --priority P` and `edit ID --priority P` (an edit without `--priority` keeps the current priority);
- `list --priority P` shows only issues with that priority (combinable with the existing filters), and `list --sort priority` orders urgent, high, normal, low, with ties by id ascending;
- the `list` table gets a `PRIORITY` column right after `STATUS`, `show` prints a `Priority: <p>` line right after the `Status:` line, and `list --json` includes the field;
- an invalid priority in any of these commands follows the existing error convention: it prints `error: invalid priority 'asap' (expected one of: low, normal, high, urgent)` (with the given value) to stderr, exits with status 2 and changes nothing.

Update the README's usage docs for the new options, and keep the test suite passing (`python3 -m unittest discover -s tests`), updating the existing tests where the output format changes.
