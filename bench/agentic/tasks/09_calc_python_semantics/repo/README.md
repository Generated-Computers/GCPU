# calc

A small, safe arithmetic expression evaluator (no `eval`), stdlib only.

```python
from calc import evaluate, CalcError
evaluate("2 * (3 + 4)")                 # 14
evaluate("max(x, 10) / 4", {"x": 12})   # 3.0
evaluate("sqrt(2) * pi")
```

CLI: `python3 -m calc [-D NAME=VALUE ...] EXPRESSION` prints the result.

Supported syntax (meant to match Python 3 arithmetic exactly):

- int and float literals: `42`, `3.14`, `.5`, `1e3`, `2.5E-4`
- names (variables, plus the constants `pi`, `e`, `tau`) and function calls `name(arg, ...)`:
  `abs`, `min`, `max`, `round`, `sqrt`, `floor`, `ceil`, `hypot`
- parentheses, unary `+`/`-`, binary `+ - * / // % **` with Python's precedence and associativity

Layout: `calc/lexer.py` (text -> tokens), `calc/parser.py` (tokens -> AST in `calc/nodes.py`),
`calc/evaluator.py` (AST -> value). Errors raise `calc.CalcError` (`calc.ParseError` for syntax errors).

Run the tests with `python3 -m unittest discover -s tests`
