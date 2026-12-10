"""Tokenizer for confl (see README.md, section Syntax).

Token kinds: KEY (bare word), STRING, NUMBER (int or float value), BOOL, PUNCT ('[', ']', '=', ','),
NEWLINE and EOF. Every token records the 1-based line and column where it starts.
"""
from .errors import ConfError

KEY, STRING, NUMBER, BOOL, PUNCT, NEWLINE, EOF = "KEY", "STRING", "NUMBER", "BOOL", "PUNCT", "NEWLINE", "EOF"
ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t"}
WORD_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


class Token(object):
    __slots__ = ("kind", "value", "line", "col")

    def __init__(self, kind, value, line, col):
        self.kind = kind
        self.value = value
        self.line = line
        self.col = col

    def __repr__(self):
        return "Token(%s, %r, %d, %d)" % (self.kind, self.value, self.line, self.col)

    def describe(self):
        if self.kind in (NEWLINE, EOF):
            return "end of line" if self.kind == NEWLINE else "end of file"
        if self.kind == STRING:
            return "string"
        return repr(self.value) if self.kind != KEY else "%r" % self.value


def strip_comments(text):
    """Drop '#' comments; the line structure is kept so that positions stay valid."""
    return "\n".join(line.split("#", 1)[0] for line in text.split("\n"))


class Lexer(object):
    def __init__(self, text):
        self.text = strip_comments(text)
        self.pos = 0
        self.line = 1
        self.col = 1

    def error(self, msg, line=None, col=None):
        return ConfError(msg, self.line if line is None else line, self.col if col is None else col)

    def peek(self, k=0):
        i = self.pos + k
        return self.text[i] if i < len(self.text) else ""

    def advance(self):
        ch = self.text[self.pos]
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def tokens(self):
        out = []
        while True:
            tok = self.next_token()
            out.append(tok)
            if tok.kind == EOF:
                return out

    def next_token(self):
        while self.peek() in (" ", "\t", "\r") and self.peek():
            self.advance()
        line, col = self.line, self.col
        ch = self.peek()
        if ch == "":
            return Token(EOF, None, line, col)
        if ch == "\n":
            self.advance()
            return Token(NEWLINE, None, line, col)
        if ch in "[]=,":
            self.advance()
            return Token(PUNCT, ch, line, col)
        if ch == '"':
            if self.text.startswith('"""', self.pos):
                return self.triple_string(line, col)
            return self.string(line, col)
        if ch == "'":
            return self.raw_string(line, col)
        if ch.isdigit() or ch in "+-":
            return self.number(line, col)
        if ch.isalpha() or ch == "_":
            return self.word(line, col)
        raise self.error("unexpected character %r" % ch)

    def string(self, line, col):
        self.advance()
        start = self.pos
        while True:
            ch = self.peek()
            if ch == "" or ch == "\n":
                raise self.error("unterminated string", line, col)
            if ch == '"' and self.text[self.pos - 1] != "\\":
                break
            self.advance()
        raw = self.text[start:self.pos]
        self.advance()
        return Token(STRING, self.unescape(raw, line, col + 1), line, col)

    def unescape(self, raw, line, col):
        """Resolve the escapes of a double-quoted string body that starts at (line, col)."""
        out = []
        i = 0
        while i < len(raw):
            ch = raw[i]
            if ch == "\\":
                nxt = raw[i + 1:i + 2]
                if nxt not in ESCAPES:
                    raise self.error("bad escape '\\%s'" % nxt, line, col + i)
                out.append(ESCAPES[nxt])
                i += 2
            else:
                out.append(ch)
                i += 1
        return "".join(out)

    def raw_string(self, line, col):
        self.advance()
        chars = []
        while True:
            ch = self.peek()
            if ch == "" or ch == "\n":
                raise self.error("unterminated string", line, col)
            self.advance()
            if ch == "'":
                return Token(STRING, "".join(chars), line, col)
            chars.append(ch)

    def triple_string(self, line, col):
        end = self.text.find('"""', self.pos + 3)
        if end < 0:
            raise self.error("unterminated string", line, col)
        value = self.text[self.pos + 3:end]
        if value.startswith("\n"):
            value = value[1:]
        self.col += end + 3 - self.pos
        self.pos = end + 3
        return Token(STRING, value, line, col)

    def number(self, line, col):
        start = self.pos
        if self.peek() in "+-":
            self.advance()
        while self.peek() and (self.peek().isdigit() or self.peek() in ".eE_" or
                               (self.peek() in "+-" and self.text[self.pos - 1] in "eE")):
            self.advance()
        text = self.text[start:self.pos]
        try:
            value = int(text) if text.lstrip("+-").replace("_", "").isdigit() else float(text)
        except ValueError:
            raise self.error("bad number %r" % text, line, col)
        return Token(NUMBER, value, line, col)

    def word(self, line, col):
        start = self.pos
        while self.peek() and self.peek() in WORD_CHARS:
            self.advance()
        text = self.text[start:self.pos]
        if text in ("true", "false"):
            return Token(BOOL, text == "true", line, col)
        return Token(KEY, text, line, col)
