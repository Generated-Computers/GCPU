"""One module per subcommand. Each has NAME, HELP, add_arguments(parser) and run(args, out).

To add a command, write the module and append it to COMMANDS (the order is the order in --help)."""
from . import close, create, edit, list_cmd, reopen, show

COMMANDS = [create, list_cmd, show, edit, close, reopen]
