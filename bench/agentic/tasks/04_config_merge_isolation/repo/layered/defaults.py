"""Built-in defaults. Never modified at runtime."""

DEFAULTS = {
    "app": {"name": "service", "debug": False, "workers": 4, "timeout": 30.0},
    "db": {
        "host": "localhost",
        "port": 5432,
        "name": "app",
        "options": {"sslmode": "prefer", "connect_timeout": 10},
    },
    "cache": {"enabled": True, "ttl": 300},
    "features": {"beta": False, "flags": []},
    "allowed_hosts": ["localhost"],
}
