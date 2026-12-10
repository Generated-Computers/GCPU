"""The deployment config schema.

A schema node is a dict with a "type" and type-specific keys:

* "string", "bool": no extra keys; "string" may have "choices" (the allowed values, in this order).
* "int" (an int, but not a bool) and "number" (an int or a float, but not a bool): optional "min" / "max"
  (inclusive bounds).
* "object": "fields" maps each allowed key to its schema node; a field with "required": True must be present.
  Keys that are not listed in "fields" are not allowed.
* "map": a dict with arbitrary keys; "values" is the schema node every value must match.
* "list": "items" is the schema node every item must match.
"""

SCHEMA = {
    "type": "object",
    "fields": {
        "name": {"type": "string", "required": True},
        "region": {"type": "string", "required": True, "choices": ["eu-west", "us-east", "ap-south"]},
        "image": {"type": "object", "required": True, "fields": {
            "repo": {"type": "string", "required": True},
            "tag": {"type": "string", "required": True},
        }},
        "replicas": {"type": "int", "min": 1, "max": 50},
        "strategy": {"type": "string", "choices": ["rolling", "recreate", "blue-green"]},
        "servers": {"type": "list", "required": True, "items": {"type": "object", "fields": {
            "host": {"type": "string", "required": True},
            "port": {"type": "int", "required": True, "min": 1, "max": 65535},
            "weight": {"type": "number", "min": 0, "max": 1},
        }}},
        "env": {"type": "map", "values": {"type": "string"}},
        "healthcheck": {"type": "object", "fields": {
            "path": {"type": "string"},
            "interval": {"type": "int", "min": 1},
            "timeout": {"type": "number", "max": 60},
        }},
        "debug": {"type": "bool"},
    },
}
