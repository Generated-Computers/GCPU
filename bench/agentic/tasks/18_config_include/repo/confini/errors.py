class ConfigError(Exception):
    """A config file problem; the message starts with '<source>:<line>: ' when it refers to a line."""
