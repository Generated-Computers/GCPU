class ConfError(Exception):
    """Syntax error at a 1-based (line, col) position of the original text."""

    def __init__(self, msg, line, col):
        Exception.__init__(self, "line %d, col %d: %s" % (line, col, msg))
        self.msg = msg
        self.line = line
        self.col = col
