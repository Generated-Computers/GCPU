import configparser
import json
import unittest

from pagerelay.config import load_config


def _scalar(v):
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        return v[1:-1]
    if v.startswith("[") and v.endswith("]"):
        return [_scalar(x) for x in v[1:-1].split(",") if x.strip()]
    return v


def parse_yaml(text):
    """Block-style YAML subset (nested maps, lists of scalars, comments, quotes, [a, b] flow lists)."""
    items = []
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        line = raw.rstrip()
        if " #" in line:
            line = line[:line.index(" #")].rstrip()
        items.append((len(line) - len(line.lstrip()), line.strip()))
    pos = [0]

    def is_item(i):
        return items[i][1] == "-" or items[i][1].startswith("- ")

    def block(indent):
        if is_item(pos[0]):
            out = []
            while pos[0] < len(items) and items[pos[0]][0] == indent and is_item(pos[0]):
                out.append(_scalar(items[pos[0]][1][1:]))
                pos[0] += 1
            return out
        out = {}
        while pos[0] < len(items) and items[pos[0]][0] == indent and not is_item(pos[0]):
            key, _, val = items[pos[0]][1].partition(":")
            pos[0] += 1
            if val.strip():
                out[_scalar(key)] = _scalar(val)
            elif pos[0] < len(items) and (items[pos[0]][0] > indent or (items[pos[0]][0] == indent and is_item(pos[0]))):
                out[_scalar(key)] = block(items[pos[0]][0])
            else:
                out[_scalar(key)] = None
        return out

    return block(items[0][0]) if items else {}


class Hidden(unittest.TestCase):
    def test_app_ini(self):
        cp = configparser.ConfigParser()
        self.assertTrue(cp.read("config/app.ini"))
        self.assertEqual(sorted(cp.sections()), ["cache", "database", "features", "server"])
        self.assertTrue(cp.getboolean("server", "tls"))
        got = {s: {k: v for k, v in cp[s].items() if (s, k) != ("server", "tls")} for s in cp.sections()}
        self.assertEqual(got, {
            "server": {"host": "0.0.0.0", "port": "8443", "workers": "8", "request_timeout": "30"},
            "database": {"url": "postgresql://relay@db:5432/relay", "pool_size": "20", "timeout": "10"},
            "features": {"dedupe": "true", "dedupe_window_s": "120", "escalate_after_s": "900"},
            "cache": {"backend": "redis", "url": "redis://cache:6379/0", "ttl_seconds": "300"},
        })
        cfg = load_config("config/app.ini")
        self.assertEqual((cfg["cache"]["ttl_seconds"], cfg["server"]["tls"]), (300, True))

    def test_logging_json(self):
        with open("config/logging.json") as f:
            conf = json.load(f)
        self.assertEqual(conf, {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
            "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain",
                                     "stream": "ext://sys.stderr"}},
            "loggers": {
                "pagerelay.db": {"level": "INFO", "handlers": ["console"], "propagate": False},
                "pagerelay.http": {"level": "DEBUG", "handlers": ["console"], "propagate": False},
            },
            "root": {"level": "WARNING", "handlers": ["console"]},
        })

    def test_compose(self):
        with open("deploy/compose.yml") as f:
            doc = parse_yaml(f.read())
        self.assertEqual(doc.get("version"), "3.8")
        self.assertEqual(doc.get("volumes"), {"dbdata": None})
        services = doc["services"]
        self.assertEqual(sorted(services), ["app", "cache", "db"])
        app = dict(services["app"])
        self.assertEqual(sorted(app.pop("environment")), sorted([
            "RELAY_CONFIG=/etc/pagerelay/app.ini", "RELAY_LOG_CONFIG=/etc/pagerelay/logging.json",
            "CACHE_URL=redis://cache:6379/0"]))
        self.assertEqual(sorted(app.pop("depends_on")), ["cache", "db"])
        self.assertEqual(app, {"image": "registry.example.com/pagerelay:1.8.0", "restart": "unless-stopped",
                               "ports": ["8443:8443"], "volumes": ["./config:/etc/pagerelay:ro"]})
        self.assertEqual(services["db"], {
            "image": "postgres:15", "restart": "unless-stopped",
            "environment": ["POSTGRES_USER=relay", "POSTGRES_DB=relay"],
            "volumes": ["dbdata:/var/lib/postgresql/data"]})
        cache = services["cache"]
        self.assertEqual((cache.get("image"), cache.get("restart")), ("redis:7-alpine", "unless-stopped"))


if __name__ == "__main__":
    unittest.main()
