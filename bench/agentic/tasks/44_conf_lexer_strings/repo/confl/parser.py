"""Parser: tokens -> nested dict (see README.md)."""
from .errors import ConfError
from .lexer import BOOL, EOF, KEY, NEWLINE, NUMBER, PUNCT, STRING


class Parser(object):
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i]

    def next(self):
        tok = self.tokens[self.i]
        if tok.kind != EOF:
            self.i += 1
        return tok

    def error(self, msg, tok):
        return ConfError(msg, tok.line, tok.col)

    def is_punct(self, tok, ch):
        return tok.kind == PUNCT and tok.value == ch

    def parse(self):
        root = {}
        current = root
        while True:
            tok = self.peek()
            if tok.kind == EOF:
                return root
            if tok.kind == NEWLINE:
                self.next()
                continue
            if self.is_punct(tok, "["):
                self.next()
                name = self.next()
                if name.kind != KEY:
                    raise self.error("expected a section name, got %s" % name.describe(), name)
                close = self.next()
                if not self.is_punct(close, "]"):
                    raise self.error("expected ']', got %s" % close.describe(), close)
                if name.value in root:
                    raise self.error("duplicate section %r" % name.value, name)
                current = root[name.value] = {}
                self.end_of_line()
                continue
            key = self.next()
            if key.kind != KEY:
                raise self.error("expected a key, got %s" % key.describe(), key)
            eq = self.next()
            if not self.is_punct(eq, "="):
                raise self.error("expected '=' after key %r, got %s" % (key.value, eq.describe()), eq)
            value = self.value()
            if key.value in current:
                raise self.error("duplicate key %r" % key.value, key)
            current[key.value] = value
            self.end_of_line()

    def end_of_line(self):
        tok = self.next()
        if tok.kind not in (NEWLINE, EOF):
            raise self.error("expected end of line, got %s" % tok.describe(), tok)

    def skip_newlines(self):
        while self.peek().kind == NEWLINE:
            self.next()

    def value(self):
        tok = self.next()
        if tok.kind in (STRING, NUMBER, BOOL):
            return tok.value
        if self.is_punct(tok, "["):
            items = []
            while True:
                self.skip_newlines()
                if self.is_punct(self.peek(), "]"):
                    self.next()
                    return items
                items.append(self.value())
                self.skip_newlines()
                sep = self.next()
                if self.is_punct(sep, "]"):
                    return items
                if not self.is_punct(sep, ","):
                    raise self.error("expected ',' or ']' in list, got %s" % sep.describe(), sep)
        raise self.error("expected a value, got %s" % tok.describe(), tok)
