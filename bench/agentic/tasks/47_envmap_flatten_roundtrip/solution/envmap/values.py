"""Encoding of leaf values as environment strings (see README.md, "Encoding")."""
import json


def encode_value(value):
    """Leaf value -> environment string."""
    if isinstance(value, str):
        try:
            json.loads(value)
        except ValueError:
            return value
    return json.dumps(value)


def decode_value(text):
    """Environment string -> leaf value: JSON if it parses, else the verbatim string."""
    try:
        return json.loads(text)
    except ValueError:
        return text
