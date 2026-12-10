"""tinytpl: a tiny line-based template renderer.

usage: python3 render.py TEMPLATE DATA.json      (prints the rendered text)

Template syntax, one construct per line:
  {% set NAME = EXPR %}        assign a variable. NOTE: `set` always assigns in the global scope,
                               also inside a for loop, so the value is still visible after the loop.
  {% for NAME in EXPR %} ... {% endfor %}     loop over a list; NAME exists only inside the loop
  {% if EXPR %} ... {% else %} ... {% endif %}   (else is optional)
  {# comment #}                a whole-line comment
  any other line               text; {{ EXPR }} is replaced by the value of EXPR

EXPR is a primary (a "string", an integer, or a dotted name like order.items) followed by any number of
filters `|name` or `|name:ARG`, where ARG is a primary. Unknown names are Undefined: they render as an empty
string, are false in `if`, and looking up an attribute of them gives Undefined again.
Unbalanced block tags raise TemplateSyntaxError.
"""
import json
import re
import sys
from decimal import Decimal


class TemplateSyntaxError(Exception):
    pass


class Undefined:
    def __bool__(self):
        return False

    def __str__(self):
        return ""


UNDEF = Undefined()
SYMBOLS = {"EUR": "€", "USD": "$", "GBP": "£"}


def f_upper(v, arg=None):
    return str(v).upper()


def f_lower(v, arg=None):
    return str(v).lower()


def f_default(v, arg=None):
    return v if v not in (None, "") and not isinstance(v, Undefined) else arg


def f_count(v, arg=None):
    return len(v) if isinstance(v, (list, dict, str)) else 0


def f_join(v, arg=", "):
    return (arg if isinstance(arg, str) else ", ").join(str(x) for x in v) if isinstance(v, list) else ""


def f_money(v, currency=None):
    if v is None or v == "" or isinstance(v, Undefined):
        return ""
    amount = Decimal(str(v)).quantize(Decimal("0.01"))
    if not currency:
        currency = "EUR"
    return "%s%s" % (SYMBOLS[currency], amount)


def f_pad(v, width=0):
    return str(v).ljust(int(width or 0))


FILTERS = {"upper": f_upper, "lower": f_lower, "default": f_default, "count": f_count, "join": f_join,
           "money": f_money, "pad": f_pad}

PRIMARY = r'"[^"]*"|-?[0-9]+|[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*'
FILTER_RE = re.compile(r"\|([a-z]+)(?::(%s))?" % PRIMARY)
EXPR_RE = re.compile(r"\s*(%s)((?:\|[a-z]+(?::(?:%s))?)*)\s*$" % (PRIMARY, PRIMARY))
TAG_RE = re.compile(r"^\s*\{%\s*(.*?)\s*%\}\s*$")
VAR_RE = re.compile(r"\{\{(.*?)\}\}")


class Context:
    def __init__(self, data):
        self.frames = [dict(data)]

    def lookup(self, name):
        for frame in reversed(self.frames):
            if name in frame:
                return frame[name]
        return UNDEF


def primary(text, ctx):
    if text.startswith('"'):
        return text[1:-1]
    if re.fullmatch(r"-?[0-9]+", text):
        return int(text)
    parts = text.split(".")
    v = ctx.lookup(parts[0])
    for p in parts[1:]:
        v = v.get(p, UNDEF) if isinstance(v, dict) else UNDEF
    return v


def evaluate(expr, ctx):
    m = EXPR_RE.match(expr)
    if not m:
        raise TemplateSyntaxError("bad expression %r" % expr.strip())
    v = primary(m.group(1), ctx)
    for name, arg in FILTER_RE.findall(m.group(2)):
        if name not in FILTERS:
            raise TemplateSyntaxError("unknown filter %r" % name)
        v = FILTERS[name](v, primary(arg, ctx)) if arg else FILTERS[name](v)
    return v


def parse(lines):
    """Turn the lines into a tree: ("text", line) / ("set", name, expr) / ("for", name, expr, body) /
    ("if", expr, then, else)."""
    root = []
    stack = [("root", root)]
    for line in lines:
        if line.strip().startswith("{#") and line.strip().endswith("#}"):
            continue
        m = TAG_RE.match(line)
        if not m:
            stack[-1][1].append(("text", line))
            continue
        words = m.group(1).split(None, 1)
        kw, rest = words[0], (words[1] if len(words) > 1 else "")
        if kw == "set":
            name, _, expr = rest.partition("=")
            stack[-1][1].append(("set", name.strip(), expr))
        elif kw == "for":
            fm = re.match(r"([A-Za-z_]\w*)\s+in\s+(.+)$", rest)
            if not fm:
                raise TemplateSyntaxError("bad for tag")
            node = ("for", fm.group(1), fm.group(2), [])
            stack[-1][1].append(node)
            stack.append(("for", node[3]))
        elif kw == "if":
            node = ("if", rest, [], [])
            stack[-1][1].append(node)
            stack.append(("if", node[2], node))
        elif kw == "else":
            if stack[-1][0] != "if":
                raise TemplateSyntaxError("unexpected else")
            node = stack.pop()[2]
            stack.append(("else", node[3]))
        elif kw in ("endfor", "endif"):
            want = ("for",) if kw == "endfor" else ("if", "else")
            if stack[-1][0] not in want:
                raise TemplateSyntaxError("unexpected %s" % kw)
            stack.pop()
        else:
            raise TemplateSyntaxError("unknown tag %r" % kw)
    if len(stack) > 1:
        raise TemplateSyntaxError("unclosed %s block" % ("if" if stack[-1][0] == "else" else stack[-1][0]))
    return root


def run(nodes, ctx, out):
    for node in nodes:
        kind = node[0]
        if kind == "text":
            out.append(VAR_RE.sub(lambda m: str(evaluate(m.group(1), ctx)), node[1]))
        elif kind == "set":
            ctx.frames[0][node[1]] = evaluate(node[2], ctx)
        elif kind == "for":
            seq = evaluate(node[2], ctx)
            for item in (seq if isinstance(seq, list) else []):
                ctx.frames.append({node[1]: item})
                try:
                    run(node[3], ctx, out)
                finally:
                    ctx.frames.pop()
        elif kind == "if":
            run(node[2] if evaluate(node[1], ctx) else node[3], ctx, out)


def render(template_text, data):
    out = []
    run(parse(template_text.splitlines()), Context(data), out)
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) != 3:
        sys.exit("usage: python3 render.py TEMPLATE DATA.json")
    with open(argv[1], encoding="utf-8") as f:
        text = f.read()
    with open(argv[2], encoding="utf-8") as f:
        data = json.load(f)
    sys.stdout.write(render(text, data))


if __name__ == "__main__":
    main(sys.argv)
