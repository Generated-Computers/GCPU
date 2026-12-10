# Contributing to lintkit

Standard library only, Python 3.8+. Run the tests with `python3 -m unittest discover -s tests -q`.

## Adding a rule

Rules are plugins: one module per rule, registered with the `@register` decorator. A new rule needs all of
the following, in the same change:

1. **Code.** Use the next number after the highest code ever assigned, counting retired codes (see the
   "Retired" table in `docs/rules/README.md`); retired codes are never reused.
2. **Module.** Create `lintkit/rules/lkNNN_<name>.py` (lower-case code, `<name>` with `_` instead of `-`)
   containing one `Rule` subclass decorated with `@register` that sets `code`, `name` (lower-case words joined
   by `-`) and `summary` (one line, no final period). Override `check_line()`, or `check_text()` for checks
   that need the whole file. Columns are 1-based.
3. **Registration.** Import the module in `lintkit/rules/__init__.py` (keep the imports sorted by code).
4. **Docs.** Copy `docs/rules/_template.md` to `docs/rules/LKNNN.md` and replace every `{{...}}` placeholder;
   the first line is `# LKNNN <name>`. Add a row `| [LKNNN](LKNNN.md) | <name> | <summary> |` to the "Active
   rules" table in `docs/rules/README.md`, sorted by code.
5. **Fixtures.** Add `tests/fixtures/LKNNN_bad.txt`, which must produce at least one finding of the rule, and
   `tests/fixtures/LKNNN_good.txt`, which must produce none.
6. **Tests.** Add a `TestLKNNN(RuleCase)` class to `tests/test_rules.py` that checks the exact findings
   (line, col, message) for the bad fixture, the good fixture and the rule's edge cases.

`tests/test_conventions.py` checks steps 1-6 for every registered rule.
