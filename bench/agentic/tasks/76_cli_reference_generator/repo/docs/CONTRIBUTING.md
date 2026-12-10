# Contributing

- Run the tests with `python3 -m unittest discover -s tests`.
- Every subcommand lives in its own module under `devtool/commands/` and is listed in
  `devtool/commands/__init__.py`.
- The "Command reference" section of `README.md` documents every subcommand and option. Keep it in
  sync with the argparse definitions whenever you add or change an option.
