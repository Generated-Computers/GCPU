"""Sub-commands. Each module defines NAME, HELP, configure(parser) and run(args, store, out) -> exit code;
see CONTRIBUTING.md for the checklist when adding one."""
from . import add, done, stats
from . import list as list_cmd

COMMANDS = {m.NAME: m for m in (add, list_cmd, done, stats)}
