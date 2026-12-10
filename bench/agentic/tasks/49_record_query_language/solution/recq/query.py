"""The --where query language: comparisons combined with not / and / or (see README.md)."""
import re

from .fields import MISSING, get_field


class QueryError(ValueError):
    pass


OPS = ("!=", "<=", ">=", "=", "<", ">", "~")
WORD_CHARS = re.compile(r"[A-Za-z0-9_.@:/+\-]+")
NUMBER = re.compile(r"-?\d+(\.\d+)?\Z")
FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*\Z")
KEYWORDS = ("and", "or", "not")
LITERALS = {"true": True, "false": False, "null": None}


class Token(object):
    __slots__ = ("kind", "text", "value", "pos")

    def __init__(self, kind, text, value, pos):
        self.kind, self.text, self.value, self.pos = kind, text, value, pos


def tokenize(text):
    tokens = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c in "()":
            tokens.append(Token(c, c, None, i))
            i += 1
            continue
        op = next((o for o in OPS if text.startswith(o, i)), None)
        if op:
            tokens.append(Token("op", op, op, i))
            i += len(op)
            continue
        if c in "'\"":
            j = i + 1
            chars = []
            while j < n and text[j] != c:
                if text[j] == "\\":
                    j += 1
                    if j >= n:
                        break
                chars.append(text[j])
                j += 1
            if j >= n:
                raise QueryError("unterminated string at position %d" % i)
            tokens.append(Token("value", text[i:j + 1], "".join(chars), i))
            i = j + 1
            continue
        m = WORD_CHARS.match(text, i)
        if not m:
            raise QueryError("unexpected character '%s' at position %d" % (c, i))
        word = m.group()
        if word.lower() in KEYWORDS:
            tokens.append(Token(word.lower(), word, None, i))
        else:
            tokens.append(Token("word", word, None, i))
        i = m.end()
    return tokens


class Parser(object):
    def __init__(self, text):
        self.tokens = tokenize(text)
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self):
        tok = self.peek()
        if tok is None:
            raise QueryError("unexpected end of query")
        self.i += 1
        return tok

    @staticmethod
    def error(tok):
        return QueryError("unexpected token '%s' at position %d" % (tok.text, tok.pos))

    def parse(self):
        node = self.or_expr()
        tok = self.peek()
        if tok is not None:
            raise self.error(tok)
        return node

    def or_expr(self):
        node = self.and_expr()
        while self.peek() is not None and self.peek().kind == "or":
            self.take()
            node = ("or", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.not_expr()
        while self.peek() is not None and self.peek().kind == "and":
            self.take()
            node = ("and", node, self.not_expr())
        return node

    def not_expr(self):
        tok = self.peek()
        if tok is not None and tok.kind == "not":
            self.take()
            return ("not", self.not_expr())
        return self.primary()

    def primary(self):
        tok = self.take()
        if tok.kind == "(":
            node = self.or_expr()
            close = self.take()
            if close.kind != ")":
                raise self.error(close)
            return node
        if tok.kind != "word" or not FIELD.match(tok.text):
            raise self.error(tok)
        op = self.take()
        if op.kind != "op":
            raise self.error(op)
        val = self.take()
        if val.kind == "value":
            value = val.value
        elif val.kind == "word":
            if NUMBER.match(val.text):
                value = float(val.text) if "." in val.text else int(val.text)
            elif val.text in LITERALS:
                value = LITERALS[val.text]
            else:
                value = val.text
        else:
            raise self.error(val)
        return ("cmp", tok.text, op.value, value)


def _kind(v):
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    if v is None:
        return "null"
    return "other"


def _compare(actual, op, value):
    if actual is MISSING:
        return False
    ka, kv = _kind(actual), _kind(value)
    if op in ("=", "!="):
        equal = ka == kv and ka != "other" and actual == value
        return equal if op == "=" else not equal
    if op == "~":
        return ka == "string" and kv == "string" and value.casefold() in actual.casefold()
    if ka != kv or ka not in ("number", "string"):
        return False
    if op == "<":
        return actual < value
    if op == "<=":
        return actual <= value
    if op == ">":
        return actual > value
    return actual >= value


def _evaluate(node, record):
    kind = node[0]
    if kind == "or":
        return _evaluate(node[1], record) or _evaluate(node[2], record)
    if kind == "and":
        return _evaluate(node[1], record) and _evaluate(node[2], record)
    if kind == "not":
        return not _evaluate(node[1], record)
    return _compare(get_field(record, node[1]), node[2], node[3])


def compile_query(text):
    """Compile a query into a predicate record -> bool. Raises QueryError for invalid queries."""
    tree = Parser(text).parse()
    return lambda record: _evaluate(tree, record)
