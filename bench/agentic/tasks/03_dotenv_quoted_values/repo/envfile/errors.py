class EnvSyntaxError(ValueError):
    """A malformed line in a .env file."""

    def __init__(self, lineno, message):
        self.lineno = lineno
        self.message = message
        ValueError.__init__(self, "line %d: %s" % (lineno, message))
