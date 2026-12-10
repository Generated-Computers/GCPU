"""Recursive-descent parser: tokens -> AST.

Grammar (lowest to highest precedence):
    expr    := term (("+" | "-") term)*
    term    := unary (("*" | "/" | "//" | "%") unary)*
    unary   := ("+" | "-") unary | power
    power   := primary ["**" unary]          (right-associative, like Python)
    primary := NUMBER | NAME | NAME "(" [expr ("," expr)*] ")" | "(" expr ")"
"""
from .errors import ParseError
from .lexer import tokenize
from .nodes import BinOp, Call, Name, Num, UnaryOp


def parse(text):
    """Parse expression text into an AST."""
    return Parser(tokenize(text)).parse()


class Parser(object):
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i]

    def advance(self):
        tok = self.tokens[self.i]
        if tok.kind != "eof":
            self.i += 1
        return tok

    def accept(self, *ops):
        tok = self.peek()
        if tok.kind == "op" and tok.value in ops:
            return self.advance()
        return None

    def expect(self, op):
        tok = self.accept(op)
        if tok is None:
            raise self.error("expected %r" % op)
        return tok

    def error(self, message):
        tok = self.peek()
        found = "end of input" if tok.kind == "eof" else repr(tok.value)
        return ParseError("%s, found %s" % (message, found), tok.pos)

    def parse(self):
        node = self.expr()
        if self.peek().kind != "eof":
            raise self.error("unexpected token")
        return node

    def expr(self):
        node = self.term()
        while True:
            tok = self.accept("+", "-")
            if tok is None:
                return node
            node = BinOp(tok.value, node, self.term())

    def term(self):
        node = self.unary()
        while True:
            tok = self.accept("*", "/", "//", "%")
            if tok is None:
                return node
            node = BinOp(tok.value, node, self.unary())

    def unary(self):
        tok = self.accept("+", "-")
        if tok is not None:
            return UnaryOp(tok.value, self.unary())
        return self.power()

    def power(self):
        node = self.primary()
        if self.accept("**"):
            return BinOp("**", node, self.unary())
        return node

    def primary(self):
        tok = self.peek()
        if tok.kind == "number":
            self.advance()
            return Num(tok.value)
        if tok.kind == "name":
            self.advance()
            if self.accept("("):
                return Call(tok.value, self.arguments())
            return Name(tok.value)
        if self.accept("("):
            node = self.expr()
            self.expect(")")
            return node
        raise self.error("expected a number, name or '('")

    def arguments(self):
        args = []
        if self.accept(")"):
            return args
        while True:
            args.append(self.expr())
            if self.accept(")"):
                return args
            self.expect(",")
