# Rules

Run `python3 -m lintkit --list-rules` to see the rules of your installed version.

## Active rules

| code | name | summary |
|---|---|---|
| [LK001](LK001.md) | trailing-whitespace | Line ends with spaces or tabs |
| [LK002](LK002.md) | tab-indent | Indentation contains a tab |
| [LK003](LK003.md) | line-too-long | Line is longer than 100 characters |
| [LK005](LK005.md) | conflict-marker | Leftover merge conflict marker |
| [LK006](LK006.md) | todo-owner | TODO or FIXME without an owner |

## Retired

Codes of retired rules are never reused.

| code | name | why |
|---|---|---|
| LK004 | no-todo | removed in 2.0: flagging every TODO was too noisy |
