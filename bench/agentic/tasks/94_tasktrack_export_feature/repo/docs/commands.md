# Commands

Global options (before the command): `--store FILE` selects the task file (default: `$TASKTRACK_STORE`, then
`./tasktrack.json`); `--version` prints the version. Commands exit with 0 on success, 1 when something went
wrong and 2 on usage errors.

## add

Add a new open task.

Usage: `tasktrack add TITLE [--due YYYY-MM-DD] [--tag TAG]...`

| option | meaning |
|---|---|
| `--due YYYY-MM-DD` | due date |
| `--tag TAG` | add a tag; repeat the option for several tags |

Example:

    $ tasktrack add "Write release notes" --due 2024-03-01 --tag docs
    added task 3

## list

List tasks in id order, one per line.

Usage: `tasktrack list [--status open|done|all] [--tag TAG]`

| option | meaning |
|---|---|
| `--status open\|done\|all` | which tasks to show (default: `open`) |
| `--tag TAG` | only tasks that have this tag |

Example:

    $ tasktrack list --status all
    [x]   1  Fix login bug #bug #auth
    [ ]   3  Write release notes (due 2024-03-01) #docs

## done

Mark one or more tasks as done. Unknown ids are reported on stderr and make the exit code 1.

Usage: `tasktrack done ID [ID]...`

| option | meaning |
|---|---|
| `ID` | id of a task to mark as done |

Example:

    $ tasktrack done 3
    done: 3 Write release notes

## stats

Show how many tasks are open, done and overdue (open with a due date before today).

Usage: `tasktrack stats [--today YYYY-MM-DD]`

| option | meaning |
|---|---|
| `--today YYYY-MM-DD` | reference date for "overdue" (default: today) |

Example:

    $ tasktrack stats
    open: 3
    done: 1
    overdue: 1
