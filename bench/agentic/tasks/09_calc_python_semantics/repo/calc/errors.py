class CalcError(Exception):
    """Any error while parsing or evaluating an expression."""


class ParseError(CalcError):
    def __init__(self, message, pos=None):
        self.pos = pos
        if pos is not None:
            message = "%s at position %d" % (message, pos)
        CalcError.__init__(self, message)
